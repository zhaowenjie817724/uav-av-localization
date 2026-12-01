"""Settings of the classical reference methods, chosen on the development rooms.

The rule is the grid filter's own: the lowest recording-equal MAE on the unperturbed recordings
of rooms 2, 8 and 15, ties going to the earlier grid entry. Every candidate stays in the table.
"""
import numpy as np

import frozen
import methods
from grid import difference
from scripts.dataset import save_csv, save_json

GRIDS = {
    "nn": [dict(visual_sd=sd) for sd in (4, 8, 16, 24, 32, 48)],
    "pda": [dict(visual_sd=sd, clutter=clutter) for sd in (4, 8, 16, 24, 32, 48) for clutter in (.01, .1, 1., 10.)],
    "pf": [dict(walk_deg=walk, nearest=nearest) for nearest in (False, True)
           for walk in (15, 30, 45, 60, 90, 120, 180)],
}
FIELDS = ("visual_sd", "clutter", "walk_deg", "nearest")


def trajectories(method, setting, recording, data):
    """One trajectory per run; only the particle filter has more than one."""
    frame, audio, cand = data["frame"], data["audio"], data["cand_geom"]
    if method == "pf":
        return [methods.conventional_particles(frame, audio, cand, recording, "clean", run, **setting)
                for run in range(methods.PARTICLE_RUNS)]
    return [methods.tracker(frame, audio, cand, method, **setting)]


def main():
    out = frozen.HERE / "dev"
    if (out / "reference-selection.json").exists():
        raise FileExistsError("The reference settings are already chosen")
    cfg = frozen.config("dev")
    rows = []
    for rec, row in frozen.recordings("dev").items():
        data = frozen.observations(row, cfg, ["clean"], "dev")["clean"]
        target = data["target"]
        for method, grid in GRIDS.items():
            for setting in grid:
                errors = []
                for pred in trajectories(method, setting, rec, data):
                    ok = np.isfinite(target) & np.isfinite(pred)
                    errors.append(np.rad2deg(np.abs(difference(pred[ok], target[ok]))).mean() if ok.any() else np.nan)
                rows.append(dict(method=method, **{k: setting.get(k, "") for k in FIELDS}, room=row["room"],
                                 recording=rec, n=int(ok.sum()), mae_deg=float(np.mean(errors))))
        print(rec, flush=True)
    save_csv(out / "reference-tuning.csv", rows)
    chosen, dev_mae = {}, {}
    for method, grid in GRIDS.items():
        means = [float(np.mean([r["mae_deg"] for r in rows if r["method"] == method and r["n"]
                                and all(r[k] == setting.get(k, "") for k in FIELDS)])) for setting in grid]
        best = int(np.argmin(means))                  # the first of equal minima
        chosen[method], dev_mae[method] = grid[best], means[best]
        print(method, grid[best], round(means[best], 3), [round(m, 2) for m in means])
    save_json(out / "reference-selection.json", {**chosen, "dev_clean_mae_deg": dev_mae})


if __name__ == "__main__":
    main()
