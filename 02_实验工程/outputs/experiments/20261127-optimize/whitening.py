"""Noise-only covariance whitening of BOTH observations and steering vectors.

This is a controlled simulation with a matched two-second noise-only calibration
prefix, not a claim of blind egonoise estimation on a flying platform.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import optimization as opt
import numpy as np
import pandas as pd
from scripts.acoustics import MicScan, mic_positions
from score import describe

HERE = Path(__file__).resolve().parent
POWER_RATIOS = (15, 5, 0, -5, -10)
SHRINKAGES = (0.1, 0.3)
DIAGNOSTIC_TEMPERATURE = 0.05  # Started before deduplicating the softmax development objective.


class WhitenedScan:
    def __init__(self, reference, sample_rate=24000, shrinkage=0.1):
        if sample_rate != 24000 or not 0 < shrinkage <= 1:
            raise ValueError("Requires 24 kHz and shrinkage in (0,1]")
        self.n_fft = 512
        self.window = np.hanning(self.n_fft)
        hz = np.fft.rfftfreq(self.n_fft, 1 / sample_rate)
        self.band = (hz >= 300) & (hz <= 2500)
        self.az = np.deg2rad(np.arange(-180, 180, 4))
        az, el = np.meshgrid(self.az, np.deg2rad([-35, 0, 35]))
        look = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=-1).reshape(-1, 3)
        delay = -mic_positions() @ look.T / 343
        # Fourier sign follows Xi(f) = exp(-2 pi j f t_i) S(f).
        steering = np.exp(-2j * np.pi * hz[self.band, None, None] * delay[None, :, :])
        if reference is None:
            inverse_root = np.broadcast_to(np.eye(4), (int(self.band.sum()), 4, 4))
        else:
            spec = self.spectrum(reference)
            if not len(spec) or not np.isfinite(spec).all() or np.mean(abs(spec) ** 2) <= 1e-12:
                raise ValueError("Noise reference is silent, short, or invalid")
            covariance = np.einsum("tfc,tfd->fcd", spec, spec.conj()) / len(spec)
            power = np.trace(covariance, axis1=1, axis2=2).real / 4
            covariance = (1 - shrinkage) * covariance + shrinkage * power[:, None, None] * np.eye(4)
            values, vectors = np.linalg.eigh(covariance)
            values = np.maximum(values, np.maximum(power[:, None] * 1e-8, 1e-12))
            inverse_root = (vectors * (1 / np.sqrt(values))[:, None, :]) @ vectors.conj().transpose(0, 2, 1)
        self.inverse_root = inverse_root
        whitened = inverse_root @ steering
        self.steering = whitened / np.maximum(np.linalg.norm(whitened, axis=1, keepdims=True), 1e-12)

    def spectrum(self, samples):
        samples = np.asarray(samples)
        if samples.ndim != 2 or samples.shape[1] != 4 or len(samples) < self.n_fft:
            raise ValueError("Expected at least 512 samples of four channels")
        frames = np.lib.stride_tricks.sliding_window_view(samples, self.n_fft, axis=0)[::256] * self.window
        return np.fft.rfft(frames, axis=-1)[:, :, self.band].transpose(0, 2, 1)

    def estimate(self, samples):
        if len(samples) < self.n_fft or np.mean(np.square(samples)) < 1e-7:
            return np.nan, 0.0
        spectrum = self.spectrum(samples)
        whitened = np.einsum("fcd,tfd->tfc", self.inverse_root, spectrum, optimize=True)
        whitened /= np.maximum(np.linalg.norm(whitened, axis=2, keepdims=True), 1e-12)
        covariance = np.einsum("tfc,tfd->fcd", whitened, whitened.conj(), optimize=True) / len(whitened)
        power = np.einsum("fcl,fcd,fdl->fl", self.steering.conj(), covariance, self.steering, optimize=True).real.mean(axis=0)
        by_azimuth = power.reshape(3, len(self.az)).max(axis=0)
        best = int(by_azimuth.argmax())
        far = np.cos(self.az - self.az[best]) < np.cos(np.deg2rad(30))
        quality = float((by_azimuth[best] - by_azimuth[far].max()) / max(abs(by_azimuth[best]), 1e-12))
        # No development quality-threshold search; same missing-peak threshold as SRP.
        return (float(self.az[best]) if quality >= .025 else np.nan), quality


def one(recording):
    start_time = time.monotonic()
    rows = opt.frozen.recordings("dev")
    if recording not in rows:
        raise ValueError("Whitening development must stay in the reserved rooms")
    row = rows[recording]
    settings = opt.frozen.settings(recording, opt.frozen.config("dev"))
    archive = opt.frozen.WORKSPACE / "data/archives"
    audio, rate = opt.frozen.features._read_audio(archive / "STARSS23/mic_dev.zip", row["audio_member"])
    noise, *_ = opt.frozen.features._interference(archive, recording, audio, rate, {**settings, "mix_to_noise_db": 15.})
    data = opt.frozen.cached("dev", recording, ["clean"])["clean"]
    # First two seconds of isolated rendered noise are the calibration reference.
    # All compared methods start afterwards; no scoring labels choose this prefix.
    keep = (data["frame"] + 1) * .1 >= 2.2
    frame = data["frame"][keep]
    candidates, strength = data["cand_geom"][keep], data["cand_association"][keep]
    targets, _ = opt.frozen.labels("dev", row)
    target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in frame])
    scanners = {"srp": MicScan(rate, settings["audio_min_margin"]), "spectral_plain": WhitenedScan(None)}
    scanners.update({f"whitened_{a}": WhitenedScan(noise[:2 * rate], shrinkage=a) for a in SHRINKAGES})
    temperature = DIAGNOSTIC_TEMPERATURE
    vision = opt.soft_visual(candidates, strength, temperature)
    result = []
    for db in POWER_RATIOS:
        field = noise * np.float32(10 ** ((15 - db) / 20))
        observations = {name: np.full(len(frame), np.nan, dtype=np.float32) for name in scanners}
        for i, f in enumerate(frame):
            if time.monotonic() - start_time > 1200:
                raise TimeoutError("Whitening budget exceeded: 20 minutes per recording")
            end = (int(f) + 1) * rate // 10
            begin = end - round(settings["audio_window_seconds"] * rate)
            chunk = audio[begin:end] + field[begin:end]
            for name, scan in scanners.items():
                observations[name][i] = scan.estimate(chunk)[0]
        ref_peak = observations["srp"]
        ref_filter = opt.posterior_filter(frame, ref_peak, opt.methods.acoustic(ref_peak) * vision)[0]
        for name, azimuth in observations.items():
            estimates = {"peak": azimuth, "weighted": opt.posterior_filter(frame, azimuth, opt.methods.acoustic(azimuth) * vision)[0]}
            for kind, point in estimates.items():
                values = describe(target, point)
                if values:
                    reference = ref_peak if kind == "peak" else ref_filter
                    valid = np.isfinite(target) & np.isfinite(point) & np.isfinite(reference)
                    delta = float(np.rad2deg(abs(opt.difference(point[valid], target[valid])) -
                        abs(opt.difference(reference[valid], target[valid]))).mean()) if valid.any() else np.nan
                    result.append(dict(recording=recording, room=row["room"], db=db, frontend=name,
                        estimator=kind, coverage_pct=100 * values["n_scored"] / np.isfinite(target).sum(),
                        paired_n=int(valid.sum()), paired_delta_deg=delta, **values))
        print(f"whitening {recording} {db:+d} dB {time.monotonic()-start_time:.1f}s", flush=True)
    return result


def run(workers, pilot):
    if (HERE / "freeze.json").exists():
        raise RuntimeError("Development is closed after freezing")
    recordings = opt.frozen.recordings("dev")
    if pilot:
        # Deterministic lexicographic first recording in each room, unrelated to outcomes.
        recordings = {next(rec for rec, row in recordings.items() if row["room"] == room): None for room in sorted(opt.DEV_ROOMS)}
    path = HERE / "dev" / ("whitening-pilot.csv" if pilot else "whitening-recordings.csv")
    if path.exists():
        raise FileExistsError(path)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for result in pool.map(one, recordings):
            rows += result
            pd.DataFrame(rows).to_csv(path, index=False)
    data = pd.DataFrame(rows)
    data.groupby(["estimator", "frontend", "db", "room"]).mae_deg.mean().groupby(
        ["estimator", "frontend", "db"]).mean().to_csv(path.with_name(path.stem + "-summary.csv"))
    if not pilot:
        values = data[data.estimator == "weighted"].groupby(["frontend", "room", "db"]).mae_deg.mean().groupby("frontend").mean()
        deltas = data[data.estimator == "weighted"].groupby(["frontend", "room", "db"]).paired_delta_deg.mean().groupby("frontend").mean()
        best = min(SHRINKAGES, key=lambda a: (deltas[f"whitened_{a}"], a))
        method = f"whitened_{best}"
        room_delta = data[(data.estimator == "weighted") & (data.frontend == method)].groupby("room").paired_delta_deg.mean()
        # Prespecified gate: lower average error, >=2 improving rooms, no loss in output coverage.
        coverage = data[data.estimator == "weighted"].groupby("frontend").coverage_pct.mean()
        adopted = bool(deltas[method] < 0 and (room_delta < 0).sum() >= 2 and coverage[method] >= coverage.srp - .1)
        opt.write_json(HERE / "dev/whitening-selection.json", dict(adopted=adopted, shrinkage=best,
            diagnostic_temperature=DIAGNOSTIC_TEMPERATURE,
            objective_mae_deg={str(k): float(v) for k, v in values.items()},
            paired_delta_deg={str(k): float(v) for k, v in deltas.items()},
            room_delta_deg={str(k): float(v) for k, v in room_delta.items()},
            gate="equal rooms and power ratios; >=2 improving rooms; output coverage loss <=0.1 percentage points",
            noise_reference="matched isolated noise first 2 s; all estimators start at 2.2 s",
            deployment_status="controlled simulation diagnostic; no blind real-flight claim",
            decision="retain as supplementary noise-calibration experiment; main cached-audio method unchanged"))
    print(data.groupby(["estimator", "frontend", "db"]).mae_deg.mean().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        raise ValueError("CPU worker budget is 1 through 4")
    run(args.workers, args.pilot)
