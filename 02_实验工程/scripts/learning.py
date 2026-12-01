"""Federated residual regression on frozen indoor image features; all angles are radians."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

Data = Mapping[str, np.ndarray]
Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
OUTPUT_KEYS = ("mu", "variance", "scale2", "df")


def wrap(angle: torch.Tensor) -> torch.Tensor:
    return torch.remainder(angle + math.pi, 2 * math.pi) - math.pi


@lru_cache(maxsize=12)
def _quadrature(device: torch.device, dtype: torch.dtype):
    nodes, weights = np.polynomial.legendre.leggauss(48)
    return (
        torch.as_tensor((nodes + 1) / 2, device=device, dtype=dtype),
        torch.as_tensor(np.log(weights / 2), device=device, dtype=dtype),
    )


def angular_nll(
    error: torch.Tensor, scale2: torch.Tensor, df: torch.Tensor | None = None
) -> torch.Tensor:
    """Log score per radian of a symmetric density truncated around its location.

    scale2 is the parent distribution's squared scale. Pass df=None for Normal.
    Integrating the resulting density over any full turn gives one.
    """
    error = wrap(error)
    if df is None:
        mass = torch.erf(math.pi / torch.sqrt(2 * scale2))
        return 0.5 * (error.square() / scale2 + torch.log(2 * math.pi * scale2)) + mass.log()

    # With t = sqrt(df)*tan(theta), the Student-t integral is proportional to
    # integral cos(theta)^(df-1) dtheta. The gamma constants cancel in the NLL.
    radial_scale = (df * scale2).sqrt()
    upper = torch.atan(math.pi / radial_scale)
    # cos(theta) <= exp(-theta^2/2); beyond this limit the relative tail is
    # below floating-point precision. It also resolves concentrated large-df cases.
    upper = torch.minimum(upper, 12 / (df - 1).sqrt())
    nodes, log_weights = _quadrature(error.device, error.dtype)
    theta = upper.unsqueeze(-1) * nodes
    log_cos = -0.5 * torch.log1p(theta.tan().square())
    log_integral = upper.log() + torch.logsumexp(
        log_weights + (df - 1).unsqueeze(-1) * log_cos, dim=-1
    )
    kernel_nll = 0.5 * (df + 1) * torch.log1p((error / radial_scale).square())
    return kernel_nll + (2 * radial_scale).log() + log_integral


class ResidualHead(nn.Module):
    """Predict a geometric-bearing correction and a Gaussian or NIG predictive scale."""

    def __init__(self, input_dim: int, head: str = "nig", hidden: int = 32):
        super().__init__()
        self.head = head.lower()
        if self.head not in {"gaussian", "nig"}:
            raise ValueError(f"Unknown regression head: {head}")
        if input_dim < 1 or hidden < 1:
            raise ValueError("input_dim and hidden must be positive")
        self.input_dim = input_dim
        self.hidden = hidden
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 if self.head == "gaussian" else 4),
        )
        # All comparisons start with the observed panoramic bearing as their mean.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor, geom: torch.Tensor) -> dict[str, torch.Tensor]:
        raw = self.net(x)
        correction = math.pi * torch.tanh(raw[:, 0] / math.pi)
        mu = wrap(geom + correction)
        if self.head == "gaussian":
            variance = F.softplus(raw[:, 1]) + 1e-4
            return dict(mu=mu, variance=variance, scale2=variance, df=torch.full_like(mu, math.inf))

        nu = F.softplus(raw[:, 1]) + 1e-4
        alpha = 1.001 + F.softplus(raw[:, 2])
        beta = F.softplus(raw[:, 3]) + 1e-4
        scale2 = beta * (1 + nu) / (alpha * nu)
        variance = scale2 * alpha / (alpha - 1)
        return dict(mu=mu, variance=variance, scale2=scale2, df=2 * alpha, evidence=2 * nu + alpha)


@dataclass(frozen=True)
class _Options:
    rounds: int = 30
    local_epochs: int = 1
    batch_size: int = 64
    lr: float = 1e-3
    hidden: int = 32
    prox_mu: float = 0.01
    evidence_reg: float = 0.01

    def __post_init__(self):
        for name in ("rounds", "local_epochs", "batch_size", "hidden"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("lr", "prox_mu", "evidence_reg"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0 or (name == "lr" and value == 0):
                raise ValueError(f"Invalid {name}: {value}")


def _observations(data: Data, input_dim: int | None = None):
    x = np.asarray(data["x"], dtype=np.float32)
    geom = np.asarray(data["geom"], dtype=np.float32)
    if x.ndim != 2 or x.shape[1] < 1 or geom.shape != (len(x),):
        raise ValueError("Expected x with shape (N,F) and geom with shape (N,)")
    if input_dim is not None and x.shape[1] != input_dim:
        raise ValueError(f"Expected {input_dim} features, received {x.shape[1]}")
    return x, geom, np.isfinite(x).all(axis=1) & np.isfinite(geom)


def _supervised(data: Data, name: str, input_dim: int | None = None) -> Batch:
    x, geom, observed = _observations(data, input_dim)
    target = np.asarray(data["target"], dtype=np.float32)
    if target.shape != geom.shape:
        raise ValueError(f"{name}: target and geom must have the same shape")
    valid = observed & np.isfinite(target)
    if not valid.any():
        raise ValueError(f"{name}: no rows with finite features, independent geometry and target")
    return tuple(torch.from_numpy(array[valid]) for array in (x, geom, target))


def weighted_average(
    states: list[Mapping[str, torch.Tensor]], counts: list[int]
) -> dict[str, torch.Tensor]:
    """FedAvg over parameter tensors using eligible training examples per client."""
    if not states or len(states) != len(counts) or any(n <= 0 for n in counts):
        raise ValueError("FedAvg requires one positive sample count for each state")
    total = sum(counts)
    result = {name: torch.zeros_like(value) for name, value in states[0].items()}
    for state, count in zip(states, counts):
        for name, value in state.items():
            result[name].add_(value, alpha=count / total)
    return result


def _scores(model: ResidualHead, x, geom, target):
    output = model(x, geom)
    error = wrap(target - output["mu"])
    df = output["df"] if model.head == "nig" else None
    return angular_nll(error, output["scale2"], df), error, output


def _fit(
    model: ResidualHead, data: Batch, options: _Options, device: torch.device, seed: int,
    anchor: list[torch.Tensor] | None = None,
) -> float:
    # Every method starts Adam afresh at each round; optimizer state is never aggregated.
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=options.lr)
    generator = torch.Generator().manual_seed(seed)
    n = len(data[0])
    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    for _ in range(options.local_epochs):
        permutation = torch.randperm(n, generator=generator)
        for indices in permutation.split(options.batch_size):
            x, geom, target = (array[indices].to(device) for array in data)
            nll, error, output = _scores(model, x, geom, target)
            objective = nll.mean()
            if model.head == "nig" and options.evidence_reg:
                objective = objective + options.evidence_reg * (error.abs() * output["evidence"]).mean()
            if anchor is not None:
                prox = sum((param - start).square().sum() for param, start in zip(model.parameters(), anchor))
                objective = objective + 0.5 * options.prox_mu * prox
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            optimizer.step()
            total_loss += objective.detach() * len(indices)
    score = total_loss.item() / (n * options.local_epochs)
    if not math.isfinite(score):
        raise FloatingPointError("Training produced a non-finite objective")
    return score


@torch.inference_mode()
def _validation_nll(model: ResidualHead, data: Batch, device: torch.device, batch_size: int) -> float:
    model.eval()
    total = torch.zeros((), dtype=torch.float64, device=device)
    for start in range(0, len(data[0]), batch_size):
        x, geom, target = (array[start:start + batch_size].to(device) for array in data)
        nll, _, _ = _scores(model, x, geom, target)
        total += nll.sum(dtype=torch.float64)
    value = total.item() / len(data[0])
    if not math.isfinite(value):
        raise FloatingPointError("Validation produced a non-finite NLL")
    return value


def train_models(
    train_by_room: Mapping[str, Data], val_by_room: Mapping[str, Data], *, head: str,
    method: str, seed: int, settings: dict, device: str,
) -> tuple[dict[str, ResidualHead], list[dict]]:
    """Fit only training rows and select the minimum validation-NLL round.

    Local uses each client's own validation rows. For all global methods model
    selection weights training rooms equally. Every method sees every eligible
    training row once per local epoch. A round is one pass per participating
    client for each configured local epoch. Optimizer state is local to that round.
    """
    options = _Options(**settings)
    method = method.lower()
    if method not in {"local", "centralized", "fedavg", "fedprox"}:
        raise ValueError(f"Unknown training method: {method}")
    if not train_by_room or set(train_by_room) != set(val_by_room):
        raise ValueError("Training and validation must contain the same nonempty set of rooms")
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    target_device = torch.device(device)
    rooms = sorted(train_by_room)
    input_dim = _observations(train_by_room[rooms[0]])[0].shape[1]
    train = {r: _supervised(train_by_room[r], f"train/{r}", input_dim) for r in rooms}
    val = {r: _supervised(val_by_room[r], f"val/{r}", input_dim) for r in rooms}
    # Construct identical CPU initial weights independent of GPU or caller RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        initial = ResidualHead(input_dim, head, options.hidden)
    federated = method in {"fedavg", "fedprox"}
    groups = {r: [r] for r in rooms} if method == "local" else {"global": rooms}
    models, history = {}, []
    for owner, active in groups.items():
        model = copy.deepcopy(initial).to(target_device)
        sizes = {r: len(train[r][0]) for r in active}
        val_sizes = {r: len(val[r][0]) for r in active}
        total_n = sum(sizes.values())
        weights = {r: size / total_n for r, size in sizes.items()}
        if method == "centralized":
            pooled = tuple(torch.cat(columns) for columns in zip(*(train[r] for r in active)))
        elif method == "local":
            pooled = train[owner]
        best_nll = math.inf
        best_state = None
        best_index = None
        parameter_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        for round_no in range(1, options.rounds + 1):
            round_start = time.perf_counter()
            losses, local_seconds = {}, {}
            aggregate_seconds = 0.0
            # Stable per-client sample orders align Local, FedAvg and FedProx.
            round_seed = seed * 1_000_003 + round_no * 10_007
            if federated:
                states = []
                anchor = None
                if method == "fedprox" and options.prox_mu:
                    anchor = [p.detach() for p in model.parameters()]
                for i, room in enumerate(active):
                    local_model = copy.deepcopy(model)
                    start = time.perf_counter()
                    losses[room] = _fit(local_model, train[room], options, target_device, round_seed + i, anchor)
                    local_seconds[room] = time.perf_counter() - start
                    states.append(local_model.state_dict())
                start = time.perf_counter()
                model.load_state_dict(weighted_average(states, list(sizes.values())))
                if target_device.type == "cuda":
                    torch.cuda.synchronize(target_device)
                aggregate_seconds = time.perf_counter() - start
                train_loss = sum(weights[r] * losses[r] for r in active)
            else:
                start = time.perf_counter()
                seed_offset = rooms.index(owner) if method == "local" else 0
                train_loss = _fit(model, pooled, options, target_device, round_seed + seed_offset)
                losses[owner] = train_loss
                local_seconds[owner] = time.perf_counter() - start

            val_losses = {r: _validation_nll(model, val[r], target_device, options.batch_size) for r in active}
            val_nll = sum(val_losses.values()) / len(val_losses)
            clients = len(active) if federated else 0
            # Downlink: first initialization and one aggregated state for each
            # validation. Clients retain that state as the next training start.
            # Uplink: parameters + int64 n_train, float64 objective, int64 n_val,
            # float64 val NLL. Logging overhead and transport headers are excluded.
            history.append(dict(
                round=round_no, method=method, head=model.head, owner=owner, device=str(target_device),
                train_n=total_n, val_n=sum(val_sizes.values()), train_loss=train_loss, val_nll=val_nll,
                train_n_by_room=sizes, val_n_by_room=val_sizes, train_loss_by_group=losses,
                val_nll_by_room=val_losses, aggregation_weights=weights if federated else {},
                local_seconds=local_seconds, aggregation_seconds=aggregate_seconds,
                round_seconds=time.perf_counter() - round_start, model_bytes=parameter_bytes,
                bytes_up=clients * (parameter_bytes + 32),
                bytes_down=clients * parameter_bytes * (1 + int(round_no == 1)),
                selected=False,
            ))
            if val_nll < best_nll:
                best_nll = val_nll
                best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
                best_index = len(history) - 1
        history[best_index]["selected"] = True
        model.load_state_dict(best_state)
        models[owner] = model.eval()
    return models, history


@torch.inference_mode()
def predict(model: ResidualHead, data: Data) -> dict[str, np.ndarray]:
    """Keep every time step; prediction only reads features and observed geometry."""
    model.eval()
    x, geom, valid = _observations(data, model.input_dim)
    out = {key: np.full(len(x), np.nan, dtype=np.float64) for key in OUTPUT_KEYS}
    device = next(model.parameters()).device
    indices = np.flatnonzero(valid)
    for start in range(0, len(indices), 2048):
        batch = indices[start:start + 2048]
        params = model(torch.from_numpy(x[batch]).to(device), torch.from_numpy(geom[batch]).to(device))
        for key in OUTPUT_KEYS:
            out[key][batch] = params[key].cpu().numpy()
    return out
