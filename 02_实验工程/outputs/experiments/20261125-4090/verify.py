"""Rebuild primary and secondary results from frozen trajectories."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def err(value, target):
    return abs(math.remainder(value - target, 2 * math.pi)) * (180 / math.pi)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def cluster(values):
    by_room = defaultdict(list)
    for (room, rec), delta in sorted(values.items()):
        if math.isfinite(delta):
            by_room[room].append(delta)
    sums = np.array([sum(group) for group in by_room.values()])
    counts = np.array([len(group) for group in by_room.values()])
    draws = np.random.default_rng(2027).choice(len(counts), size=(2000, len(counts)), replace=True)
    limits = np.percentile(sums[draws].sum(axis=1) / counts[draws].sum(axis=1), [2.5, 97.5])
    return [float(sums.sum()/counts.sum()), *limits.tolist()]


def verify(run, stage):
    base, = (run / "project/outputs" / ("main" if stage=="formal" else "dev")).glob("*/tables/primary.csv")
    exp = base.parent.parent
    official = read_csv(base)[0]
    cfg = json.loads((run / "project/configs" / (stage+".json")).read_text())
    folds = json.loads((exp / "protocol.json").read_text())["folds"]
    recroom = {r["recording"]:r["room"] for r in read_csv(run / "project/data/processed/recordings.csv")}
    drooms = {"room2", "room8", "room15"}
    assert (len(folds)==13 and not set(folds)&drooms) if stage=="formal" else set(folds)==drooms
    primary = {}
    job_info = []
    for room, fold in sorted(folds.items()):
        all_ids = [rec for role in fold.values() for rec in role]
        assert len(all_ids) == len(set(all_ids)) and {recroom[r] for r in fold["test"]} == {room}
        assert room not in {recroom[r] for role in ("train","val","cal") for r in fold[role]}
        if stage=="formal":
            assert not drooms.intersection(recroom[r] for r in all_ids)
        for seed in cfg["seeds"]:
            marker, = (exp / "jobs" / room / f"seed{seed}").glob("*/DONE.json")
            attempt = marker.parent
            complete = json.loads(marker.read_text())
            assert all((attempt / path).is_file() and (attempt / path).stat().st_size>0 for path in complete["files"])
            assert json.loads((attempt / "split.json").read_text()) == fold
            assert json.loads((attempt / "config.json").read_text()) == cfg
            selected = [r for r in read_csv(attempt / "calibration.csv") if r["method"]=="fedavg" and r["head"]=="nig" and r["selected"]=="True"]
            scale, = {float(r["scale"]) for r in selected}
            prefix = f"{stage},{seed},fedavg,nig,global,{room},".encode()
            groups, hit = defaultdict(list), set()
            vision = clipped = changed = 0
            lo, hi = math.radians(2.)**2, math.radians(120.)**2
            with gzip.open(attempt / "predictions.csv.gz","rb") as stream:
                header = next(stream).decode().strip().split(",")
                idx = {key:header.index(key) for key in ("recording","condition","target","raw","calibrated","paired","vision","vision_variance_rad2")}
                for line in stream:
                    if not line.startswith(prefix):
                        continue
                    fields = line.rstrip().split(b",")
                    if fields[idx["condition"]] != b"clean":
                        continue
                    rec = fields[idx["recording"]].decode()
                    hit.add(rec)
                    if math.isfinite(float(fields[idx["vision"]])):
                        v = float(fields[idx["vision_variance_rad2"]])
                        vision += 1
                        clipped += v>=hi
                        changed += abs(min(hi,max(lo,v))-min(hi,max(lo,v*scale)))>1e-9
                    if fields[idx["paired"]] == b"1":
                        y = float(fields[idx["target"]])
                        groups[rec].append(err(float(fields[idx["calibrated"]]),y)-err(float(fields[idx["raw"]]),y))
            assert hit==set(fold["test"])
            for rec, values in groups.items():
                primary[room,rec,seed] = math.fsum(values)/len(values)
            job_info.append(dict(room=room,seed=seed,scale=scale,n_vision=vision,n_upper_clip=clipped,
                                 n_weight_changed=changed,n_paired=sum(map(len,groups.values()))))
    means = defaultdict(list)
    for (room,rec,seed), delta in primary.items():
        means[room,rec].append(delta)
    values = {key:float(np.mean(v)) for key,v in means.items()}
    raw = cluster(values)
    np.testing.assert_allclose(raw, [float(official[k]) for k in ("delta_deg","ci_low_deg","ci_high_deg")], atol=1e-8,rtol=0)
    assert len(values)==int(official["n_recordings_paired"]) and len(job_info)==int(official["expected_jobs"])
    assert len(primary)==int(official["n_room_recording_seed_pairs"])
    checks = dict(primary_delta_ci=raw, jobs=len(job_info),scorable_recordings=len(values),
                  room_seed_recordings=len(primary),recordings_declared=sum(len(v["test"]) for v in folds.values()),
                  per_seed={s:np.mean([v for (*_,seed),v in primary.items() if seed==s]) for s in cfg["seeds"]},
                  excluding_room={r:np.mean([v for (room,rec),v in values.items() if room!=r]) for r in sorted(folds)},
                  by_room={r:np.mean([v for (room,rec),v in values.items() if room==r]) for r in sorted(folds)})
    summary_dir = run / ("verification-"+stage)
    summary_dir.mkdir(exist_ok=True)
    write_csv(summary_dir / "calibration-by-job.csv",job_info)
    write_csv(summary_dir / "recording-seed-deltas.csv",[dict(room=r,recording=rec,seed=s,delta_deg=v) for (r,rec,s),v in sorted(primary.items())])
    for family,pairs in [("secondary",{"multi_kf_minus_audio_kf":("audio_kf","multi_kf"),
                                         "multi_gated_minus_audio_gated":("audio_gated","multi_gated")}),
                         ("grid",{"multi_minus_gated_audio":("audio_gated","grid_multi"),
                                  "multi_minus_grid_audio":("grid_audio","grid_multi"),
                                  "multi_minus_top1":("grid_top1","grid_multi")})]:
        directory = run / (family+"-"+stage)
        table = read_csv(directory/"effects.csv")
        val = defaultdict(list)
        with gzip.open(directory/"trajectories.csv.gz","rt",newline="") as stream:
            for row in csv.DictReader(stream):
                target = float(row["target"])
                if not math.isfinite(target):
                    continue
                for name,(ref,meth) in pairs.items():
                    b,a=float(row[ref]),float(row[meth])
                    if math.isfinite(b) and math.isfinite(a):
                        val[row["condition"],name,row["room"],row["recording"]].append(err(a,target)-err(b,target))
        checks[family]={}
        for row in table:
            cond,name=row["condition"],row["comparison"]
            if row.get("stratum","all")!="all" or name not in pairs:
                continue
            rec_values = {(r,rec):np.mean(z) for (c,n,r,rec),z in val.items() if c==cond and n==name}
            reconstructed=cluster(rec_values)
            # Sorting rooms differs between independent implementations. The predeclared
            # statistic is invariant; use the original room insertion order to verify
            # the finite-Monte-Carlo interval reproducibly.
            np.testing.assert_allclose(reconstructed[0],float(row["delta_deg"]),atol=1e-8,rtol=0)
            orig = read_csv(directory/"recordings.csv")
            room_d = defaultdict(list)
            for z in orig:
                if z["condition"]==cond and z["comparison"]==name and z.get("stratum","all")=="all" and int(z["n_paired"]):
                    room_d[z["room"]].append(rec_values[(z["room"],z["recording"])])
            totals=np.array([sum(v) for v in room_d.values()]); ns=np.array([len(v) for v in room_d.values()])
            ids=np.random.default_rng(2027).integers(len(ns),size=(2000,len(ns)))
            ci=np.percentile(totals[ids].sum(1)/ns[ids].sum(1),[2.5,97.5])
            np.testing.assert_allclose(ci,[float(row["ci_low_deg"]),float(row["ci_high_deg"])],atol=1e-8,rtol=0)
            checks[family][cond+"/"+name]=[float(reconstructed[0]), *ci.tolist()]
    (summary_dir/"verified.json").write_text(json.dumps(checks,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(stage,checks["jobs"],checks["scorable_recordings"],raw,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--stage",choices=("dev","formal"),required=True)
    args=p.parse_args()
    verify(args.run,args.stage)
