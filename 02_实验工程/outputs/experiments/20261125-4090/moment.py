"""Audit the observable circular second moment used as a Kalman noise variance."""
import argparse
from collections import defaultdict
import csv
import gzip
from itertools import groupby, repeat
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre

from association import difference, interval


NODES, W = roots_legendre(96)


def second_moment(s2, df):
    # Substitution r = sqrt(df*s2)*tan(phi) cancels the Student-t normalizer.
    result = np.full_like(s2, np.nan, dtype=float)
    valid = np.isfinite(s2) & np.isfinite(df)
    if not np.any(valid):
        return result
    k = np.sqrt(df[valid]*s2[valid])[:,None]
    phi = (np.arctan(np.pi/k)/2)*(NODES+1)
    logw = np.log(W) + (df[valid,None]-1)*np.log(np.cos(phi))
    weights = np.exp(logw-logw.max(1,keepdims=True))
    result[valid] = np.sum(weights*(k*np.tan(phi))**2,axis=1)/weights.sum(1)
    return result


def check():
    for s in (.001,.05,.5,5.,100.):
        for df in (2.01,3.,30.,200.):
            def pdf(x):
                return math.exp(-.5*(df+1)*math.log1p(x*x/(df*s)))
            z=quad(pdf,0,np.pi,epsabs=1e-12)[0]
            ref=quad(lambda x:x*x*pdf(x),0,np.pi,epsabs=1e-12)[0]/z
            np.testing.assert_allclose(second_moment(np.array([s]),np.array([df])),ref,rtol=3e-7,atol=1e-10)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--stage",choices=["dev","formal"],required=True)
    args=parser.parse_args()
    run=args.run.resolve()
    if args.stage=="formal" and not json.loads((run/"moment-dev/decision.json").read_text())["advanced"]:
        raise ValueError("Development criterion not met")
    check()
    sys.path.insert(0,str(run/"project"))
    from scripts.dataset import save_csv, save_json
    from scripts.evaluation import _circular_average, _kalman, _settings
    t,=(run/"project/outputs"/("main" if args.stage=="formal" else "dev")).glob("*/tables/primary.csv")
    cfg=json.loads((run/"project/configs"/(args.stage+".json")).read_text())
    opts=_settings(cfg["tracking"])
    lo,hi=np.deg2rad([opts["min_visual_sd_deg"],opts["max_visual_sd_deg"]])**2
    folder=run/("moment-"+args.stage)
    folder.mkdir(exist_ok=False)
    data=[]
    with gzip.open(folder/"trajectories.csv.gz","wt",newline="",compresslevel=1) as out:
        writer=csv.writer(out)
        writer.writerow(["room","recording","seed","condition","frame","target","original_cal","moment_raw","moment_cal"])
        for f in sorted(t.parent.parent.glob("jobs/*/*/*/predictions.csv.gz")):
            with gzip.open(f,"rt",newline="") as src:
                filtered=(r for r in csv.DictReader(src) if r["method"]=="fedavg" and r["head"]=="nig" and r["owner"]=="global")
                for key, lines in groupby(filtered,lambda r:(r["room"],r["recording"],r["seed"],r["condition"])):
                    rows=list(lines)
                    def col(name,dtype=float):
                        return np.array([r[name] for r in rows],dtype=dtype)
                    frames,a,v=col("frame",int),col("audio"),col("vision")
                    s,d=col("vision_scale2_rad2"),col("vision_df")
                    init=_circular_average(a,v,.5)
                    init=np.where(np.isfinite(init),init,a)
                    def track(scale):
                        var=second_moment(s*scale,d)
                        return _kalman(frames,a,v,np.clip(var,lo,hi),opts,init)[0]
                    before,after=track(1.),track(float(rows[0]["scale_multiplier"]))
                    original,y=col("calibrated"),col("target")
                    keep=np.isfinite(y)&np.isfinite(before)&np.isfinite(after)&np.isfinite(original)
                    meta=dict(zip(("room","recording","seed","condition"),key))
                    for label,ref in (("moment_cal_minus_moment_raw",before),("moment_cal_minus_original_cal",original)):
                        error=np.rad2deg(abs(difference(after[keep],y[keep]))-abs(difference(ref[keep],y[keep])))
                        data.append(dict(**meta,comparison=label,paired=int(keep.sum()),
                                         delta_deg=float(np.mean(error)) if keep.any() else np.nan))
                    writer.writerows(zip(*(repeat(i) for i in key),frames,y,original,before,after))
    save_csv(folder/"recording-seeds.csv",data)
    grouped=defaultdict(list)
    for r in data:
        if np.isfinite(r["delta_deg"]):
            grouped[r["condition"],r["comparison"],r["room"],r["recording"]].append(r["delta_deg"])
    recording=[dict(condition=c,comparison=comp,room=r,recording=rec,delta_deg=float(np.mean(val))) for (c,comp,r,rec),val in grouped.items()]
    save_csv(folder/"recordings.csv",recording)
    effects=[]
    for c,comp in sorted({(r["condition"],r["comparison"]) for r in recording}):
        group=[r for r in recording if r["condition"]==c and r["comparison"]==comp]
        delta,low,high,n=interval(group)
        rooms=defaultdict(list)
        for r in group: rooms[r["room"]].append(r["delta_deg"])
        effects.append(dict(condition=c,comparison=comp,delta_deg=delta,ci_low_deg=low,ci_high_deg=high,
                            n_rooms=n,recordings=len(group),rooms_improved=sum(float(np.mean(v))<0 for v in rooms.values())))
    save_csv(folder/"effects.csv",effects)
    clean={r["comparison"]:r for r in effects if r["condition"]=="clean"}
    advanced=all(r["delta_deg"]<0 for r in clean.values()) and clean["moment_cal_minus_original_cal"]["rooms_improved"]>=2
    if args.stage=="dev":
        save_json(folder/"decision.json",dict(advanced=bool(advanced),clean=list(clean.values())))
    print(args.stage, "advance", bool(advanced),list(clean.values()))


if __name__=="__main__":
    main()
