"""Summarize heterogeneity by room, capture site and worst recordings."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main():
    base=Path(__file__).resolve().parent
    meta={r["recording"]:r for r in read(base/"project/data/processed/recordings.csv")}
    grid=[r for r in read(base/"grid-formal/recordings.csv") if r["condition"]=="clean" and int(r["n_paired"])]
    learned=defaultdict(list)
    for r in read(base/"verification-formal/recording-seed-deltas.csv"):
        learned[r["room"],r["recording"]].append(float(r["delta_deg"]))
    values=defaultdict(dict)
    for (room,recording),v in learned.items():
        values["fedavg_calibrated_minus_raw"][recording]=mean(v)
    for r in grid:
        values[r["comparison"]][r["recording"]]=float(r["delta_deg"])
    summaries=[]
    for method,rec_values in values.items():
        for field in ("room","site"):
            groups=defaultdict(list)
            for rec,d in rec_values.items():
                groups[meta[rec][field]].append(d)
            for label,vals in sorted(groups.items()):
                others=[v for rec,v in rec_values.items() if meta[rec][field]!=label]
                summaries.append(dict(comparison=method,grouping=field,group=label,recordings=len(vals),
                                      delta_deg=mean(vals),delta_excluding_group_deg=mean(others) if others else float("nan"),
                                      recordings_improved=sum(v<0 for v in vals)))
    out=base/"quality"
    out.mkdir(exist_ok=True)
    write(out/"original-room-site-effects.csv",summaries)
    ranked=sorted([r for r in grid if r["comparison"]=="multi_minus_grid_audio"],key=lambda r:float(r["delta_deg"]),reverse=True)
    write(out/"original-recordings-by-loss.csv",ranked)


if __name__=="__main__":
    main()
