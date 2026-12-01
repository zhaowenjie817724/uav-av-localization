"""Estimators compared in the confirmation protocol.

The multi-candidate filter itself is imported unchanged from the frozen run (grid.py). Everything
added here is a reference method: classical association rules inside the earlier gated Kalman
tracker, a particle implementation, and ablations obtained by switching off model components.
Angles are radians; `frame` counts 100 ms label bins.
"""
import hashlib
import json
import math

import numpy as np
from scipy.special import i0e

import frozen
from grid import ANGLES, COST, difference, estimate, likelihood
from grid2 import smooth

SELECTED = json.loads((frozen.RUN / "grid-dev/selection.json").read_text(encoding="utf-8"))
AUDIO_SD, RESET_RATE = SELECTED["audio_sd_deg"], SELECTED["reset_rate_per_s"]
AUDIO_FLOOR, VISUAL_SD, VISUAL_FLOOR, WALK_DEG = .2, 8, .5, 15
LAG_FRAMES = 6                                    # 0.6 s of look-ahead in the fixed-lag variant
PARTICLE_RUNS = 3                                 # independent runs averaged like baseline seeds
# Gated constant-velocity tracker of the earlier audit (scripts.evaluation defaults + audio_gated settings).
TRACKER = dict(audio_sd=20., gate=3.84, restart_after=2, angle_sd=30., speed_sd=60., process=225.)


def acoustic(audio, floor=AUDIO_FLOOR):
    return likelihood(audio[:, None], AUDIO_SD, floor)


def visual(candidates, floor=VISUAL_FLOOR):
    return likelihood(candidates, VISUAL_SD, floor)


def frozen_filters(frame, audio, candidates):
    """The three filters of the frozen protocol; grid_multi is the method under test."""
    sound = acoustic(audio)
    return {"grid_audio": estimate(frame, audio, sound, RESET_RATE),
            "grid_top1": estimate(frame, audio, sound * visual(candidates[:, :1]), RESET_RATE),
            "grid_multi": estimate(frame, audio, sound * visual(candidates), RESET_RATE)}


def lagged(frame, audio, candidates):
    """The same model read out with LAG_FRAMES of future observations."""
    sound = acoustic(audio)
    return {"lag_audio": smooth(frame, audio, sound, RESET_RATE, LAG_FRAMES),
            "lag_multi": smooth(frame, audio, sound * visual(candidates), RESET_RATE, LAG_FRAMES)}


def ablations(frame, audio, candidates):
    """grid_multi with one robustness term removed at a time, then all three."""
    full = acoustic(audio) * visual(candidates)
    bare = acoustic(audio, 0.) * visual(candidates, 0.)
    return {"multi_no_reset": estimate(frame, audio, full, 0.),
            "multi_no_visual_floor": estimate(frame, audio, acoustic(audio) * visual(candidates, 0.), RESET_RATE),
            "multi_no_audio_floor": estimate(frame, audio, acoustic(audio, 0.) * visual(candidates), RESET_RATE),
            "multi_bare": estimate(frame, audio, bare, 0.)}


def always_readout(speech, frame):
    """Baseline azimuth at every requested label frame: the speech vector with the largest norm.

    speech is tracks x xyz x speech classes x label frames, as saved by run_baseline.py. This is
    the 'always' readout of the frozen baseline protocol; frames past the network output are NaN.
    """
    vectors = speech.transpose(0, 2, 1, 3).reshape(6, 3, -1)
    inside = frame < vectors.shape[-1]
    vectors = vectors[:, :, frame[inside]]
    best = np.linalg.norm(vectors, axis=1).argmax(axis=0)
    column = np.arange(vectors.shape[-1])
    out = np.full(len(frame), np.nan)
    out[inside] = np.arctan2(vectors[best, 1, column], vectors[best, 0, column])
    return out


def stacked(frame, baseline_azimuth, candidates):
    """The frozen filter fed with a network's azimuth instead of the SRP-PHAT peak; no setting changes."""
    sound = acoustic(baseline_azimuth)
    return {"stack_audio": estimate(frame, baseline_azimuth, sound, RESET_RATE),
            "stack_multi": estimate(frame, baseline_azimuth, sound * visual(candidates), RESET_RATE)}


def _wrap(angle):
    return (angle + math.pi) % math.tau - math.pi


def tracker(frame, audio, candidates, rule=None, visual_sd=8., clutter=.1):
    """Gated constant-velocity angle tracker with visual candidates associated after the acoustic update.

    rule None: acoustic only; reproduces the earlier audio_gated trajectory.
    rule 'nn': the gated candidate nearest to the current bearing is assimilated as a measurement.
    rule 'pda': probabilistic data association over the gated candidates. `clutter` is
        lambda (1 - P_D P_G) / P_D in rad^-1, the weight of the hypothesis that no candidate is the talker.
    The N-th consecutive gated acoustic bearing restarts the track there, as in the earlier tracker.
    """
    opt = TRACKER
    out = np.full(len(frame), np.nan)
    theta, speed, gated_run = math.nan, 0., 0
    initial = math.radians(opt["angle_sd"])**2, 0., math.radians(opt["speed_sd"])**2
    p00, p01, p11 = initial
    q = math.radians(1.)**2 * opt["process"]
    audio_r, visual_r = math.radians(opt["audio_sd"])**2, math.radians(visual_sd)**2
    for i in range(len(frame)):
        a = audio[i]
        heard = math.isfinite(a)
        if math.isnan(theta):
            if heard:
                theta = out[i] = a
            continue
        dt = (frame[i] - frame[i - 1]) * .1
        theta = _wrap(theta + dt * speed)
        p00 += 2. * dt * p01 + dt**2 * p11 + q * dt**3 / 3.
        p01 += dt * p11 + q * dt**2 / 2.
        p11 += q * dt
        if heard:
            heard = _wrap(a - theta)**2 <= opt["gate"] * (p00 + audio_r)
            gated_run = 0 if heard else gated_run + 1
        if gated_run >= opt["restart_after"]:
            theta, speed, gated_run = a, 0., 0
            p00, p01, p11 = initial
            out[i] = theta
            continue
        if heard:
            s = p00 + audio_r
            innovation = _wrap(a - theta)
            theta = _wrap(theta + p00 / s * innovation)
            speed += p01 / s * innovation
            p11 -= p01**2 / s
            p00, p01 = p00 * audio_r / s, p01 * audio_r / s
        if rule is not None:
            s = p00 + visual_r
            nu = _wrap(candidates[i][np.isfinite(candidates[i])] - theta)
            nu = nu[nu**2 <= opt["gate"] * s]
            if len(nu):
                if rule == "nn":
                    beta0, mean, spread = 0., nu[np.argmin(np.abs(nu))], 0.
                else:
                    weight = np.exp(-.5 * nu**2 / s)
                    total = clutter * math.sqrt(math.tau * s) + weight.sum()
                    beta0, mean = 1. - weight.sum() / total, float(weight @ nu) / total
                    spread = float(weight @ nu**2) / total - mean**2
                k0, k1 = p00 / s, p01 / s
                theta = _wrap(theta + k0 * mean)
                speed += k1 * mean
                # Covariance of the standard update, kept with weight 1 - beta0, plus the spread of innovations.
                c00, c01, c11 = p00 * visual_r / s, p01 * visual_r / s, p11 - p01**2 / s
                p00, p01, p11 = (beta0 * p00 + (1 - beta0) * c00 + spread * k0 * k0,
                                 beta0 * p01 + (1 - beta0) * c01 + spread * k0 * k1,
                                 beta0 * p11 + (1 - beta0) * c11 + spread * k1 * k1)
        out[i] = theta
    return out


def _kernel(delta, sd):
    """von Mises kernel with mean one over the circle, the continuous form of grid.likelihood's kernel."""
    kappa = 1. / np.deg2rad(sd)**2
    return np.exp(kappa * (np.cos(delta) - 1.)) / i0e(kappa)


def particle_rng(recording, condition, run):
    digest = hashlib.sha256(f"{recording}|{condition}|particle|{run}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def particles(frame, audio, candidates, rng, count=1000, *, audio_sd=AUDIO_SD, visual_sd=VISUAL_SD,
              walk_deg=WALK_DEG, reset_rate=RESET_RATE, audio_floor=AUDIO_FLOOR,
              visual_floor=VISUAL_FLOOR, nearest=False):
    """Bootstrap particle filter on the circle, resampled at every step.

    The defaults sample the model of the grid filter. The conventional form used as a reference has
    no reset, no uniform floors and scores each particle against its nearest candidate (nearest=True).
    The output is the grid cell with the least expected circular error under the weighted particles.
    """
    out = np.full(len(frame), np.nan)
    cell = math.tau / len(ANGLES)
    x = prev = None
    for i in range(len(frame)):
        heard = np.isfinite(audio[i])
        if x is None:
            if not heard:
                continue
            x = rng.uniform(-np.pi, np.pi, count)
        else:
            dt = (frame[i] - frame[i - 1]) * .1
            x = x + rng.normal(0., np.deg2rad(walk_deg) * math.sqrt(dt), count)
            if reset_rate:
                jump = rng.random(count) < 1. - math.exp(-reset_rate * dt)
                x[jump] = rng.uniform(-np.pi, np.pi, int(jump.sum()))
            x = _wrap(x)
        weight = np.ones(count)
        if heard:
            weight *= audio_floor + (1. - audio_floor) * _kernel(x - audio[i], audio_sd)
        seen = candidates[i][np.isfinite(candidates[i])]
        if len(seen):
            kernels = _kernel(x[:, None] - seen, visual_sd)
            pooled = kernels.max(axis=1) if nearest else kernels.mean(axis=1)
            weight *= visual_floor + (1. - visual_floor) * pooled
        total = weight.sum()
        # Without floors every weight can underflow; the cloud then stays where it is.
        weight = weight / total if total > 0 else np.full(count, 1. / count)
        p = np.bincount(np.rint((x + np.pi) / cell).astype(int) % len(ANGLES), weights=weight,
                        minlength=len(ANGLES))
        risk = COST @ p
        tied = np.flatnonzero(risk <= risk.min() + 1e-12)
        ref = audio[i] if prev is None else prev
        prev = out[i] = ANGLES[tied[np.argmin(np.abs(difference(ANGLES[tied], ref)))]]
        x = x[np.searchsorted(np.cumsum(weight), (rng.random() + np.arange(count)) / count).clip(max=count - 1)]
    return out


def conventional_particles(frame, audio, candidates, recording, condition, run, walk_deg, nearest):
    """The reference particle filter: no reset and no uniform floors, so every observation is trusted."""
    return particles(frame, audio, candidates, particle_rng(recording, condition, run), reset_rate=0.,
                     audio_floor=0., visual_floor=0., walk_deg=walk_deg, nearest=nearest)


def self_check():
    rng = np.random.default_rng(3)
    frame = np.cumsum(rng.choice([2, 2, 2, 4], size=200))
    truth = np.where(np.arange(200) < 100, .5, -2.)
    audio = _wrap(truth + rng.normal(0, .15, 200))
    audio[[0, 30, 31, 120]] = np.nan
    audio[rng.random(200) < .15] = rng.uniform(-np.pi, np.pi)          # spurious acoustic peaks
    cand = np.full((200, 8), np.nan)
    cand[:, 0], cand[:, 1], cand[:, 2] = -2. + rng.normal(0, .02, 200), .5 + rng.normal(0, .02, 200), 2.4
    cand[rng.random((200, 8)) < .1] = np.nan
    # The acoustic-only tracker is the earlier one, step for step.
    from scripts.evaluation import _kalman, _settings
    gated = _settings({"nis_threshold": 3.84, "restart_after": 2, "audio_sd_deg": 20.})
    absent = np.full(200, np.nan)
    np.testing.assert_allclose(tracker(frame, audio, cand), _kalman(frame, audio, absent, absent, gated, audio)[0],
                               rtol=0, atol=1e-12)
    # One candidate inside the gate: association is certain, so PDA without clutter equals nearest neighbour.
    one = cand[:, :1]
    np.testing.assert_allclose(tracker(frame, audio, one, "pda", 8., 0.), tracker(frame, audio, one, "nn", 8.),
                               rtol=0, atol=1e-9)
    # Overwhelming clutter leaves the acoustic track untouched.
    np.testing.assert_allclose(tracker(frame, audio, cand, "pda", 8., 1e12), tracker(frame, audio, cand),
                               rtol=0, atol=1e-6)

    def mae(pred):
        ok = np.isfinite(pred)
        return np.rad2deg(np.abs(difference(pred[ok], truth[ok]))).mean()

    # The particle filter with the default model tracks the grid filter it approximates.
    grid = frozen_filters(frame, audio, cand)["grid_multi"]
    sampled = particles(frame, audio, cand, np.random.default_rng(0), 4000)
    assert np.array_equal(np.isnan(grid), np.isnan(sampled))
    assert abs(mae(grid) - mae(sampled)) < 2., (mae(grid), mae(sampled))
    assert np.mean(np.abs(difference(grid, sampled))[np.isfinite(grid)] <= np.deg2rad(6.01)) > .9
    # The baseline readout is the frozen protocol's 'always' readout.
    import importlib.util
    spec = importlib.util.spec_from_file_location("baseline_score", frozen.BASELINE / "score.py")
    score = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score)
    speech = rng.normal(0, .3, (3, 3, 2, 500)).astype(np.float32)
    wanted = np.arange(0, 520, 2)
    theirs = score.readouts(speech, wanted, np.zeros(len(wanted)), difference)["always"]
    np.testing.assert_array_equal(always_readout(speech, wanted), theirs)
    # Lag 0 of the smoother is the causal filter.
    np.testing.assert_array_equal(smooth(frame, audio, acoustic(audio) * visual(cand), RESET_RATE, 0), grid)


if __name__ == "__main__":
    self_check()
    print("methods self-check passed")
