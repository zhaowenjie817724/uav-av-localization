"""Development rooms only (2, 8, 15): how the frozen stack behaves on the strong network's output.

Diagnostic written after the supplement was frozen; it selects nothing and feeds no sealed trajectory.
Rows: equal-weight stack, soft-weighted stack at each explored temperature, time filter without vision.
"""
import numpy as np
import pandas as pd
import strong
from strong import frozen, methods, v3, difference

rule = strong.json.loads((strong.HERE / "selection.json").read_text())["readout"]
rows = []
for rec, row in frozen.recordings("dev").items():
    targets, _ = frozen.labels("dev", row)
    data = strong.raw("dev", rec)
    for condition, cache in frozen.cached("dev", rec, strong.CONDITIONS).items():
        frame, cand = cache["frame"], cache["cand_geom"]
        target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in frame])
        az = strong.readout(data, frame, rule)
        tracks = {"baseline": az, **methods.stacked(frame, az, cand),
                  "stack_top1": methods.estimate(frame, az, methods.acoustic(az) * methods.visual(cand[:, :1]), methods.RESET_RATE)}
        for t in v3.TEMPERATURES:
            vision = v3.soft_visual(cand, cache["cand_association"], t)
            tracks[f"weighted_T{t}"] = v3.posterior_filter(frame, az, methods.acoustic(az) * vision)[0]
        near = np.abs(difference(cand, target[:, None]))
        covered = np.isfinite(target) & (np.nanmin(np.where(np.isfinite(near), near, np.inf), axis=1) <= np.deg2rad(15))
        for name, value in tracks.items():
            ok = np.isfinite(target) & np.isfinite(value) & np.isfinite(az)
            e = np.rad2deg(np.abs(difference(value[ok], target[ok])))
            rows.append(dict(recording=rec, room=row["room"], condition=condition, estimator=name, n=int(ok.sum()),
                             mae_deg=e.mean(), hit15_pct=100 * (e <= 15 + 1e-6).mean(),
                             candidate_within15_pct=100 * covered[np.isfinite(target)].mean()))
table = pd.DataFrame(rows)
table.to_csv(strong.HERE / "dev-diagnostic-recordings.csv", index=False)
room = table.groupby(["condition", "estimator", "room"])[["mae_deg", "hit15_pct"]].mean()
print(room.mae_deg.unstack().assign(room_mean=lambda d: d.mean(axis=1)).round(2).to_string())
print(table.groupby("room").candidate_within15_pct.mean().round(1).to_string())
