import math

import numpy as np
import pytest
import torch
from scipy import stats

from scripts.learning import ResidualHead, angular_nll, predict, train_models, weighted_average, wrap


def sample(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, size=(n, 4)).astype(np.float32)
    geom = rng.uniform(-np.pi, np.pi, size=n).astype(np.float32)
    target = (geom + 0.3 * x[:, 0] + np.pi) % (2 * np.pi) - np.pi
    geom[0] = np.nan
    target[-1] = np.nan
    return dict(x=x, geom=geom, target=target)


def train(head, method, **extra):
    train_by_room = {r: sample(n, 11 + n) for r, n in [("r1", 10), ("r2", 18)]}
    val_by_room = {r: sample(n, 23 + n) for r, n in [("r1", 7), ("r2", 9)]}
    settings = dict(rounds=2, local_epochs=1, hidden=5, batch_size=4, **extra)
    return train_models(train_by_room, val_by_room, head=head, method=method, settings=settings, seed=11, device="cpu")


def test_wrap_and_sample_weighting():
    delta = torch.tensor(math.radians(179 - (-179)), dtype=torch.float64)
    assert math.degrees(wrap(delta).item()) == pytest.approx(-2)
    states = [{"p": torch.tensor(2.0)}, {"p": torch.tensor(6.0)}]
    assert weighted_average(states, [1, 3])["p"].item() == 5.0


@pytest.mark.parametrize("df", [np.inf, 2.002, 3.5, 30.0, 3000.0, 1e6])
def test_angular_density_values_and_gradients(df):
    scales = np.array([1e-4, 0.04, 0.7, 5.0, 100.0, 1e3])
    errors = np.array([4e-5, -0.04, 2 * np.pi + 0.3, 3.14, -2.6, 2.2])
    wrapped = (errors + math.pi) % (2 * math.pi) - math.pi
    base = stats.norm if df == np.inf else stats.t(df)
    expected = -base.logpdf(wrapped / scales) + np.log(scales)
    expected += np.log(2 * base.cdf(math.pi / scales) - 1)
    e = torch.tensor(errors, dtype=torch.float64, requires_grad=True)
    scale2 = torch.tensor(scales**2, dtype=torch.float64, requires_grad=True)
    degrees = None if df == np.inf else torch.full_like(e, df, requires_grad=True)
    actual = angular_nll(e, scale2, degrees)
    np.testing.assert_allclose(actual.detach().numpy(), expected, atol=2e-7, rtol=2e-8)
    actual.sum().backward()
    assert torch.isfinite(scale2.grad).all() and torch.isfinite(e.grad).all()
    if degrees is not None:
        assert torch.isfinite(degrees.grad).all()


@pytest.mark.parametrize("head", ["gaussian", "nig"])
@pytest.mark.parametrize("method", ["local", "centralized", "fedavg", "fedprox"])
def test_train_predict_and_restore(head, method):
    models, history = train(head, method)
    assert set(models) == ({"r1", "r2"} if method == "local" else {"global"})
    selected = [row for row in history if row["selected"]]
    assert {row["owner"] for row in selected} == set(models)
    data = sample(13, 91)
    data_without_labels = {k: v for k, v in data.items() if k != "target"}
    for owner, model in models.items():
        rows = [row for row in history if row["owner"] == owner]
        winner = next(row for row in selected if row["owner"] == owner)
        assert winner["val_nll"] == min(row["val_nll"] for row in rows)
        if method.startswith("fed"):
            assert rows[0]["train_n_by_room"] == {"r1": 8, "r2": 16}
            assert rows[0]["aggregation_weights"]["r1"] == pytest.approx(1 / 3)
            assert rows[0]["bytes_up"] == 2 * (rows[0]["model_bytes"] + 32)
        else:
            assert rows[0]["bytes_up"] == rows[0]["bytes_down"] == 0
        out = predict(model, data_without_labels)
        for key in ("mu", "variance", "scale2", "df"):
            assert np.isnan(out[key][0])
        assert np.isfinite(out["mu"][1:]).all()
        assert np.max(abs(out["mu"][1:])) <= np.pi
        assert np.all(out["variance"][1:] > 0)
        if head == "nig":
            df = out["df"][1:]
            assert (df > 2).all()
            np.testing.assert_allclose(out["variance"][1:], out["scale2"][1:] * df / (df - 2), rtol=2e-6)
        else:
            assert np.isposinf(out["df"][1:]).all()
            np.testing.assert_array_equal(out["variance"], out["scale2"])
        restored = ResidualHead(4, head, 5)
        restored.load_state_dict(model.state_dict())
        np.testing.assert_equal(out["mu"], predict(restored, data)["mu"])


def test_fedprox_with_zero_mu_matches_fedavg():
    fedavg, _ = train("nig", "fedavg")
    fedprox, _ = train("nig", "fedprox", prox_mu=0.0)
    for left, right in zip(fedavg["global"].parameters(), fedprox["global"].parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_room_without_eligible_train_samples_is_reported():
    valid = sample(8, 1)
    empty = {**valid, "geom": np.full(8, np.nan)}
    with pytest.raises(ValueError, match="train/r1"):
        train_models({"r1": empty}, {"r1": valid}, head="nig", method="fedavg",
                     seed=0, settings={}, device="cpu")
