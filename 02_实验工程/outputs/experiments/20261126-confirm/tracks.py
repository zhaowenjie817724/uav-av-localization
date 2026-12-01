"""Label-free trajectories of every compared estimator on one stage.

Nothing here reads a label or a room, so the evaluation-set trajectories exist, with their
hashes, before the evaluation labels are obtained. score.py joins the labels afterwards.

Usage: python tracks.py dev|formal|eval
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import frozen
import methods
from association import refine

FILTERS = ("audio", "grid_audio", "grid_top1", "grid_multi", "lag_audio", "lag_multi",
           "multi_no_reset", "multi_no_visual_floor", "multi_no_audio_floor", "multi_bare",
           "kf_audio", "kf_nn", "kf_pda", "near30", "near30_kf",
           *(f"pf_run{run}" for run in range(methods.PARTICLE_RUNS)), "yolox_multi")
STACKS = ("baseline", "stack_audio", "stack_multi", "stack_yolox")
GZIP = {"method": "gzip", "compresslevel": 1, "mtime": 0}        # the same bytes on every run


def filters(recording, condition, data, chosen, yolox):
    """Column -> trajectory of the estimators that need only the cached observations."""
    frame, audio, cand = data["frame"], data["audio"], data["cand_geom"]
    near, _ = refine(audio, cand)
    out = {"audio": audio, **methods.frozen_filters(frame, audio, cand), **methods.lagged(frame, audio, cand),
           **methods.ablations(frame, audio, cand),
           "kf_audio": methods.tracker(frame, audio, cand),
           "kf_nn": methods.tracker(frame, audio, cand, "nn", **chosen["nn"]),
           "kf_pda": methods.tracker(frame, audio, cand, "pda", **chosen["pda"]),
           # The decision rule of the earlier audit: the nearest person within 30 degrees replaces the peak.
           "near30": near, "near30_kf": methods.tracker(frame, near, cand)}
    for run in range(methods.PARTICLE_RUNS):
        out[f"pf_run{run}"] = methods.conventional_particles(frame, audio, cand, recording, condition, run,
                                                             **chosen["pf"])
    out["yolox_multi"] = np.full(len(frame), np.nan) if yolox is None else methods.estimate(
        frame, audio, methods.acoustic(audio) * methods.visual(yolox), methods.RESET_RATE)
    return out


def stacks(frame, speech, cand, yolox):
    """Column -> trajectory of one baseline model and of the frozen filter fed with its azimuth."""
    azimuth = methods.always_readout(speech, frame)
    both = methods.stacked(frame, azimuth, cand)
    return {"baseline": azimuth, **both,
            "stack_yolox": np.full(len(frame), np.nan) if yolox is None else
            methods.stacked(frame, azimuth, yolox)["stack_multi"]}


def one(job):
    stage, recording, chosen = job
    plain, models = [], []
    for condition, data in frozen.cached(stage, recording).items():
        frame = data["frame"]
        yolox = frozen.yolox_candidates(stage, recording, condition)
        if stage == "eval" and yolox is None:
            raise ValueError(f"Missing evaluation YOLOX export: {recording} [{condition}]")
        if yolox is not None:
            if not np.array_equal(yolox["frame"], frame):
                raise ValueError(f"YOLOX export of {recording} is on another time grid")
            yolox = yolox["cand_geom"]
        head = {"recording": recording, "condition": condition}
        columns = filters(recording, condition, data, chosen, yolox)
        plain.append(pd.DataFrame({**head, "frame": frame, **{c: np.asarray(columns[c], dtype=np.float64) for c in FILTERS}}))
        outputs = frozen.baseline_outputs(stage, recording, condition)
        expected = {f"{family}_s{seed}" for family in frozen.EVAL_FAMILIES for seed in frozen.SEEDS}
        if stage == "eval" and set(outputs) != expected:
            raise ValueError(f"Missing evaluation baseline models: {sorted(expected - set(outputs))}")
        for tag, speech in outputs.items():
            columns = stacks(frame, speech, data["cand_geom"], yolox)
            models.append(pd.DataFrame({**head, "model": tag, "frame": frame,
                                        **{c: np.asarray(columns[c], dtype=np.float64) for c in STACKS}}))
    return plain, models


def main():
    stage, = sys.argv[1:]
    if stage not in frozen.STAGES:
        raise SystemExit(__doc__)
    methods.self_check()
    out = frozen.folder(stage)
    targets = {name: out / name for name in ("trajectories.csv.gz", "baseline-tracks.csv.gz", "tracks.sha256")}
    if any(path.exists() for path in targets.values()):
        raise FileExistsError(f"Trajectories of the {stage} stage already exist")
    if stage == "eval":
        frozen.verify_freeze()
        if any((frozen.EVAL_ARCHIVES / name).exists() for name in frozen.EVAL_MD5):
            raise RuntimeError("Evaluation labels are on this machine before the trajectories are fixed")
    out.mkdir(parents=True, exist_ok=True)
    # The reference settings always come from the real development rooms, also in a rehearsal.
    chosen = json.loads((frozen.HERE / "dev/reference-selection.json").read_text(encoding="utf-8"))
    jobs = [(stage, rec, chosen) for rec in frozen.recordings(stage)]
    plain, models = [], []
    with ProcessPoolExecutor(max_workers=12) as pool:
        for done, (a, b) in enumerate(pool.map(one, jobs), 1):
            plain += a
            models += b
            print(f"{done}/{len(jobs)}", end="\r", flush=True)
    empty = pd.DataFrame(columns=["recording", "condition", "model", "frame", *STACKS])
    pd.concat(plain).to_csv(targets["trajectories.csv.gz"], index=False, compression=GZIP)
    pd.concat(models or [empty]).to_csv(targets["baseline-tracks.csv.gz"], index=False, compression=GZIP)
    lines = [f"{frozen.sha256(targets[name])}  {name}\n" for name in ("trajectories.csv.gz", "baseline-tracks.csv.gz")]
    targets["tracks.sha256"].write_text("".join(lines), encoding="utf-8")
    tags = sorted({tag for frame in models for tag in frame["model"].unique()})
    print(f"{stage}: {len(jobs)} recordings, {sum(map(len, plain))} steps, baseline models {tags}")
    print("".join(lines), end="")


if __name__ == "__main__":
    main()
