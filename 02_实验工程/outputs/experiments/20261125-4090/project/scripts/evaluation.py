"""Offline, recording-level calibration and evaluation for STARSS23 bearings.

Angles are radians internally. Each integer frame denotes a 100 ms annotation
bin. The visual location distribution is symmetric about the predicted angle
and truncated to signed shortest-arc residuals in [-pi, pi). The untruncated
model variance is a separate, bounded candidate for the Kalman update.
"""

import math

import numpy as np
from scipy import special, stats


LEVELS = (50, 80, 90)
FILTERS = ("fixed", "raw", "calibrated")
DEFAULTS = {
    "audio_sd_deg": 35.0,
    "fixed_visual_sd_deg": 25.0,
    "min_visual_sd_deg": 2.0,
    "max_visual_sd_deg": 120.0,
    "process_noise_deg2_s3": 225.0,
    "initial_angle_sd_deg": 30.0,
    "initial_speed_sd_deg_s": 60.0,
    "visual_weight": 0.5,
    "nis_threshold": None,
    "restart_after": None,
}
# Label-derived strata reported beside every score: frames without any other
# annotated sound event, and frames whose target lies inside the occlusion mask.
STRATA = ("speech_only", "target_masked")


def _wrap(angle):
    return (angle + math.pi) % math.tau - math.pi


def _vector(table, name, size=None, *, allow_inf=False):
    values = np.asarray(table[name], dtype=np.float64)
    if values.ndim != 1 or (size is not None and values.size != size):
        raise ValueError(f"{name} must be a one-dimensional vector of length {size}")
    if not allow_inf and np.isinf(values).any():
        raise ValueError(f"{name} contains infinity; mark missing observations with NaN")
    return values


def _residual_data(target, pred):
    mu = _vector(pred, "mu", target.size)
    scale2 = _vector(pred, "scale2", target.size)
    df = _vector(pred, "df", target.size, allow_inf=True)
    observed = np.isfinite(mu)
    if np.any(~(scale2[observed] > 0)) or np.any(~(df[observed] > 2)):
        raise ValueError("finite visual predictions require scale2 > 0 and df > 2 (or +inf)")
    valid = np.isfinite(target) & observed
    return _wrap(target[valid] - mu[valid]), scale2[valid], df[valid]


def _visual_scores(residual, scale2, df, multiplier, *, intervals):
    """Density per radian and central shorter-arc intervals on the same support."""
    count = len(residual)
    result = {"visual_n": count, "visual_nll": math.nan}
    if intervals:
        for level in LEVELS:
            result[f"coverage_{level}"] = math.nan
            result[f"width_{level}_deg"] = math.nan
    if count == 0:
        return result

    scaled = scale2 * multiplier
    if not np.all(np.isfinite(scaled) & (scaled > 0)):
        raise ValueError("calibrated scale2 is outside the finite positive range")
    sd = np.sqrt(scaled)
    normal = np.isposinf(df)
    student = ~normal
    z = residual / sd
    mass = np.empty(count)
    base_logpdf = np.empty(count)
    mass[normal] = special.erf(math.pi / (math.sqrt(2.0) * sd[normal]))
    base_logpdf[normal] = stats.norm.logpdf(z[normal]) - np.log(sd[normal])
    # For Student-t, P(|T|<=u) = I_{u^2/(df+u^2)}(1/2, df/2).
    # This also preserves small masses when 2*CDF(u)-1 would cancel.
    if np.any(student):
        radius = 1.0 / (1.0 + df[student] * (scaled[student] / math.pi**2))
        mass[student] = special.betainc(0.5, df[student] / 2.0, radius)
        base_logpdf[student] = stats.t.logpdf(z[student], df[student]) - np.log(sd[student])
    result["visual_nll"] = float(np.mean(np.log(mass) - base_logpdf))
    if not math.isfinite(result["visual_nll"]):
        raise ValueError("non-finite circular NLL")

    if intervals:
        for level in LEVELS:
            probability = (level / 100.0) * mass
            half = np.empty(count)
            half[normal] = math.sqrt(2.0) * sd[normal] * special.erfinv(probability[normal])
            if np.any(student):
                u = special.betaincinv(0.5, df[student] / 2.0, probability[student])
                half[student] = sd[student] * np.sqrt(df[student] * u / (1.0 - u))
            result[f"coverage_{level}"] = float(np.mean(np.abs(residual) <= half))
            result[f"width_{level}_deg"] = float(np.rad2deg(2.0 * half).mean())
    return result


def choose_scale(by_room: dict, scales: list[float]) -> tuple[float, list[dict]]:
    """Select a single variance multiplier using only independent calibration blocks.

    A room contributes its mean NLL, regardless of its sample count. Rooms
    without finite target/prediction pairs are reported with count zero.
    Exact ties prefer the candidate nearest one in log space, then the smaller
    multiplier. Every record includes the number of contributing rooms.
    """
    candidates = sorted(set(float(s) for s in scales))
    if not candidates or not all(math.isfinite(s) and s > 0 for s in candidates):
        raise ValueError("calibration scales must be a nonempty list of finite positive values")
    by_room_residual = {
        room: _residual_data(_vector(data, "target"), pred)
        for room, (data, pred) in sorted(by_room.items())
    }
    active = sum(len(residual) > 0 for residual, _, _ in by_room_residual.values())
    if not active:
        raise ValueError("calibration has no paired finite visual predictions and targets in any room")

    rows = []
    room_means = {}
    for scale in candidates:
        entries = []
        for room, params in by_room_residual.items():
            score = _visual_scores(*params, scale, intervals=False)
            entries.append({
                "room": room, "scale": scale, "n_valid": score["visual_n"],
                "room_nll": score["visual_nll"],
            })
        mean_nll = float(np.mean([r["room_nll"] for r in entries if r["n_valid"]]))
        room_means[scale] = mean_nll
        rows.extend(dict(r, mean_room_nll=mean_nll, n_active_rooms=active) for r in entries)
    best = min(candidates, key=lambda s: (room_means[s], abs(math.log(s)), s))
    for row in rows:
        row["selected"] = row["scale"] == best
        row["at_grid_boundary"] = row["scale"] in (candidates[0], candidates[-1])
    return best, rows


def _settings(settings):
    unknown = settings.keys() - DEFAULTS.keys()
    if unknown:
        raise ValueError(f"unknown tracking settings: {sorted(unknown)}")
    values = DEFAULTS | settings
    for name, value in values.items():
        if name in ("nis_threshold", "restart_after") and value is None:
            continue
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        if name == "visual_weight":
            if not 0 <= value <= 1:
                raise ValueError("visual_weight must lie in [0, 1]")
        elif name == "process_noise_deg2_s3":
            if value < 0:
                raise ValueError("process_noise_deg2_s3 must be nonnegative")
        elif value <= 0:
            raise ValueError(f"{name} must be positive")
    if values["min_visual_sd_deg"] > values["max_visual_sd_deg"]:
        raise ValueError("min_visual_sd_deg exceeds max_visual_sd_deg")
    restart = values["restart_after"]
    if restart is not None and (type(restart) is not int or values["nis_threshold"] is None):
        raise ValueError("restart_after must be a positive integer used together with nis_threshold")
    return values


def _circular_average(audio, vision, weight):
    """Either single modality falls back to itself; an antipodal tie is missing."""
    estimate = np.where(np.isfinite(audio), audio, vision)
    both = np.isfinite(audio) & np.isfinite(vision)
    resultant = (1 - weight) * np.exp(1j * audio[both]) + weight * np.exp(1j * vision[both])
    estimate[both] = np.where(np.abs(resultant) > 1e-12, np.angle(resultant), np.nan)
    return _wrap(estimate)


def _kalman(frame, audio, vision, visual_r, settings, initial_bearing):
    """Constant-velocity angle filter. Gate both sensors against the same prior.

    With restart_after = N, the N-th consecutive gated acoustic bearing declares a
    talker change: the track restarts at that bearing with the initial covariance.
    Without it a gated filter cannot leave the previous talker.
    """
    size = len(frame)
    output = np.full(size, np.nan)
    used_audio = np.zeros(size, dtype=bool)
    used_vision = np.zeros(size, dtype=bool)
    theta = math.nan
    speed = 0.0
    p00 = math.radians(settings["initial_angle_sd_deg"])**2
    p01 = 0.0
    p11 = math.radians(settings["initial_speed_sd_deg_s"])**2
    initial_covariance = p00, p01, p11
    q = math.radians(1.0)**2 * settings["process_noise_deg2_s3"]
    audio_r = math.radians(settings["audio_sd_deg"])**2
    threshold = settings["nis_threshold"]
    restart = settings["restart_after"]
    gated_run = 0
    for i in range(size):
        a, v = audio[i], vision[i]
        audio_valid, vision_valid = math.isfinite(a), math.isfinite(v)
        if math.isnan(theta):
            # The same initialization and covariance are used in all three
            # variants. No observation is assimilated twice on the first frame.
            if math.isfinite(initial_bearing[i]):
                theta = initial_bearing[i]
                used_audio[i], used_vision[i] = audio_valid, vision_valid
                output[i] = theta
            continue
        dt = (frame[i] - frame[i - 1]) * 0.1
        theta = _wrap(theta + dt * speed)
        p00 += 2.0 * dt * p01 + dt**2 * p11 + q * dt**3 / 3.0
        p01 += dt * p11 + q * dt**2 / 2.0
        p11 += q * dt
        if threshold is not None:
            if audio_valid:
                audio_valid = _wrap(a - theta)**2 <= threshold * (p00 + audio_r)
                gated_run = 0 if audio_valid else gated_run + 1
            if vision_valid and _wrap(v - theta)**2 > threshold * (p00 + visual_r[i]):
                vision_valid = False
            if restart is not None and gated_run >= restart:
                theta, speed, gated_run = a, 0.0, 0
                p00, p01, p11 = initial_covariance
                used_audio[i] = True
                output[i] = theta
                continue
        used_audio[i], used_vision[i] = audio_valid, vision_valid
        # The observation covariance is diagonal. Update audio, then vision,
        # re-wrapping the innovation at the intermediate posterior.
        for value, variance, valid in ((a, audio_r, audio_valid), (v, visual_r[i], vision_valid)):
            if valid:
                s = p00 + variance
                innovation = _wrap(value - theta)
                theta = _wrap(theta + p00 / s * innovation)
                speed += p01 / s * innovation
                p11 -= p01**2 / s
                p00, p01 = p00 * variance / s, p01 * variance / s
        output[i] = theta
    return output, used_audio, used_vision


def evaluate_recording(data: dict, pred: dict, *, scale: float, settings: dict) -> tuple[dict, list[dict]]:
    """Produce per-frame radian estimates and per-recording metrics in degrees.

    Each call resets all filter states and uses actual frame deltas. A posterior
    propagates through missing measurements. Raw observation and fixed-weight
    baselines have no temporal memory. The primary paired mask covers the three
    fusion filters. A second mask also requires an acoustic-only filter output.
    Calibration scores use observed visual
    predictions before any filtering or gating. An empty metric is NaN.
    Optional boolean concurrent_event and target_masked vectors only select the
    frames of the stratified scores; they never reach a filter.
    """
    config = _settings(settings)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    frame = np.asarray(data["frame"])
    if (frame.ndim != 1 or not np.issubdtype(frame.dtype, np.integer)
            or np.any(frame < 0) or np.any(frame[1:] <= frame[:-1])):
        raise ValueError("frame must contain strictly increasing nonnegative integer indices")
    frame = frame.astype(np.int64, copy=False)
    audio = _wrap(_vector(data, "audio", len(frame)))
    geom = _wrap(_vector(data, "geom", len(frame)))
    vision = _wrap(_vector(pred, "mu", len(frame)))
    variance = _vector(pred, "variance", len(frame))
    if np.any(np.isfinite(vision) & ~np.isfinite(geom)):
        raise ValueError("a predicted visual bearing requires an observed geometric bearing")
    if np.any(~(variance[np.isfinite(vision)] > 0)):
        raise ValueError("finite visual bearings require positive finite observation variance")
    weighted = _circular_average(audio, vision, config["visual_weight"])
    # An exact audio-vision tie in the equal-weight initial mean falls back to audio.
    initial = _circular_average(audio, vision, 0.5)
    initial = np.where(np.isfinite(initial), initial, audio)
    tracks = {
        "frame": frame, "audio": audio, "geom": geom, "vision": vision,
        "fixed_weight": weighted, "vision_variance_rad2": variance,
        "vision_scale2_rad2": _vector(pred, "scale2", len(frame)),
        "vision_df": _vector(pred, "df", len(frame), allow_inf=True),
        "scale_multiplier": np.full(len(frame), scale),
    }
    lower = math.radians(config["min_visual_sd_deg"])**2
    upper = math.radians(config["max_visual_sd_deg"])**2
    fixed = np.full(len(frame), math.radians(config["fixed_visual_sd_deg"])**2)
    absent = np.full(len(frame), np.nan)
    tracks["audio_kf"], tracks["audio_kf_used_audio"], _ = _kalman(
        frame, audio, absent, absent, config, audio
    )
    for name, r in zip(FILTERS, (fixed, variance, variance * scale)):
        r = np.clip(r, lower, upper)
        tracks[name], tracks[name + "_used_audio"], tracks[name + "_used_vision"] = _kalman(
            frame, audio, vision, r, config, initial
        )

    # Ground truth is first consulted here, after every output has been produced.
    target = _vector(data, "target", len(frame))
    tracks["target"] = target
    eligible = np.isfinite(target)
    # Absent flags mean no concurrent sound event and no occlusion mask.
    flags = {name: np.asarray(data[name], dtype=bool) if name in data else np.zeros(len(frame), dtype=bool)
             for name in ("concurrent_event", "target_masked")}
    if any(values.shape != frame.shape for values in flags.values()):
        raise ValueError("concurrent_event and target_masked must have one value per frame")
    tracks.update(flags)
    strata = dict(zip(STRATA, (~flags["concurrent_event"], flags["target_masked"])))
    paired = eligible.copy()
    for name in FILTERS:
        paired &= np.isfinite(tracks[name])
    tracks["paired"] = paired
    acoustic_pairs = paired & np.isfinite(tracks["audio_kf"])
    tracks["paired_audio_kf"] = acoustic_pairs
    acoustic_error = np.rad2deg(np.abs(_wrap(tracks["audio_kf"][acoustic_pairs] - target[acoustic_pairs])))
    valid_count = int(eligible.sum())
    n_paired = int(paired.sum())
    dist_params = _residual_data(target, pred)
    raw_error = np.rad2deg(np.abs(_wrap(tracks["raw"][paired] - target[paired])))
    rows = []
    for name in ("audio", "audio_kf", "vision", "fixed_weight", *FILTERS):
        values = tracks[name]
        valid = eligible & np.isfinite(values)
        n = int(valid.sum())
        errors = np.abs(np.rad2deg(_wrap(values - target)))
        row = {
            "variant": name, "n_target": valid_count, "n_scored": n,
            "no_output_rate": 1.0 - n / valid_count if valid_count else math.nan,
            "mae_deg": float(errors[valid].mean()) if n else math.nan,
            "p95_deg": float(np.percentile(errors[valid], 95)) if n else math.nan,
        }
        for label, members in strata.items():
            subset = valid & members
            row[f"n_{label}"] = int(subset.sum())
            row[f"mae_{label}_deg"] = float(errors[subset].mean()) if subset.any() else math.nan
        if name in (*FILTERS, "audio_kf"):
            matched_errors = errors[acoustic_pairs]
            row.update({
                "n_paired_audio_kf": len(matched_errors),
                "mae_on_audio_kf_pairs_deg": float(matched_errors.mean()) if len(matched_errors) else math.nan,
                "paired_delta_vs_audio_kf_deg": float(np.mean(matched_errors - acoustic_error))
                if len(matched_errors) else math.nan,
            })
        if name == "audio_kf":
            used = tracks["audio_kf_used_audio"]
            row.update(n_prediction_only=int(np.count_nonzero(valid & ~used)),
                       n_audio_observed=int(np.isfinite(audio).sum()),
                       n_audio_rejected=int(np.count_nonzero(np.isfinite(audio) & ~used)))
        if name in FILTERS:
            used_audio, used_vision = tracks[name + "_used_audio"], tracks[name + "_used_vision"]
            row.update({
                "n_paired": n_paired, "paired_mae_deg": float(errors[paired].mean()) if n_paired else math.nan,
                "paired_delta_vs_raw_deg": float(np.mean(errors[paired] - raw_error)) if n_paired else math.nan,
                "paired_label_seconds": 0.1 * n_paired,
                "n_prediction_only": int(np.count_nonzero(valid & ~used_audio & ~used_vision)),
                "n_audio_rejected": int(np.count_nonzero(np.isfinite(audio) & ~used_audio)),
                "n_vision_rejected": int(np.count_nonzero(np.isfinite(vision) & ~used_vision)),
                "n_audio_observed": int(np.count_nonzero(np.isfinite(audio))),
                "n_vision_observed": int(np.count_nonzero(np.isfinite(vision))),
            })
        if name in ("raw", "calibrated"):
            row.update(_visual_scores(*dist_params, 1.0 if name == "raw" else scale, intervals=True))
        rows.append(row)
    return tracks, rows
