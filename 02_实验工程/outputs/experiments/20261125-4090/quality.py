"""Check saved checkpoints, method coverage and invariants of the real perturbation pairs."""
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch


ROOT=Path(__file__).resolve().parent
PROJECT=ROOT/"project"
sys.path.insert(0,str(PROJECT))
from scripts.dataset import save_csv, save_json
from scripts.learning import ResidualHead


def main():
    dest=ROOT/"quality"
    dest.mkdir(exist_ok=True)
    checks={}
    feature_rows=[]
    for rec in sorted((PROJECT/"data/processed/features").iterdir()):
        key,=rec.iterdir()
        assert {p.name for p in key.iterdir()}=={"clean.npz","noise.npz","occlusion.npz","both.npz"}
        settings={}
        for name in ("clean","noise","occlusion","both"):
            with np.load(key/(name+".npz"),allow_pickle=False) as archive:
                assert not {"target","face_id","concurrent_event","target_masked"}.intersection(archive.files)
                settings[name]={k:archive[k] for k in ("frame","audio","audio_margin","geom","x","cand_geom","cand_x")}
        for obs in settings.values():
            assert np.array_equal(obs["frame"],settings["clean"]["frame"]) and np.all(np.diff(obs["frame"])==2)
        for x,y in (("clean","occlusion"),("noise","both")):
            for k in ("audio","audio_margin"):
                np.testing.assert_array_equal(settings[x][k],settings[y][k])
        for x,y in (("clean","noise"),("occlusion","both")):
            for k in ("geom","x","cand_geom","cand_x"):
                np.testing.assert_array_equal(settings[x][k],settings[y][k])
        feature_rows.append(dict(recording=rec.name,feature_key=key.name,frames=len(settings["clean"]["frame"])))
    assert len(feature_rows)==147
    save_csv(dest/"feature-pairs.csv",feature_rows)
    checks["cache_recordings"]=len(feature_rows)
    checks["cache_files"]=4*len(feature_rows)
    checks["base_frames"]=sum(row["frames"] for row in feature_rows)
    checkpoints=0
    by_stage=defaultdict(int)
    for path in sorted((PROJECT/"outputs").glob("*/*/jobs/*/*/*/checkpoints/*.pt")):
        obj=torch.load(path,map_location="cpu",weights_only=True)
        model=ResidualHead(obj["input_dim"],obj["head"],obj["hidden"])
        model.load_state_dict(obj["state_dict"],strict=True)
        assert np.isfinite(obj["scale"]) and obj["scale"]>0
        with torch.inference_mode():
            result=model(torch.zeros((2,obj["input_dim"])),torch.zeros(2))
            for key in ("mu","variance","scale2"):
                assert torch.isfinite(result[key]).all().item()
        checkpoints+=1
        by_stage[path.relative_to(PROJECT/"outputs").parts[0]]+=1
    checks["checkpoint_counts"]=dict(by_stage)
    assert checkpoints>0 and set(by_stage)=={"main","dev"}
    confs = {tuple(x.values()) for x in json.loads((PROJECT/"configs/formal.json").read_text())["models"]}
    for marker in (PROJECT/"outputs/main").glob("*/jobs/*/*/*/DONE.json"):
        with (marker.parent/"metrics.csv").open(newline="") as f:
            combos={(r["method"],r["head"],r["condition"]) for r in csv.DictReader(f)}
        assert combos=={(m,h,c) for m,h in confs for c in ["clean","noise","occlusion","both"]}
    gridrows=defaultdict(lambda: [0,0,[],[],[],[]])
    with gzip.open(ROOT/"grid-formal/trajectories.csv.gz","rt",newline="") as f:
        for row in csv.DictReader(f):
            target=float(row["target"])
            if not np.isfinite(target):
                continue
            key=(row["condition"],row["room"],row["recording"])
            entry=gridrows[key]
            entry[0]+=1
            values=np.array([float(row[k]) for k in ("grid_audio","grid_top1","grid_multi","audio_gated")])
            if not np.isfinite(values).all():
                continue
            entry[1]+=1
            errors=np.rad2deg(np.abs((values-target+np.pi)%(2*np.pi)-np.pi))
            for i,val in enumerate(errors):
                entry[i+2].append(val)
    stats=[]
    for (condition,room,recording),(n,paired,*models) in sorted(gridrows.items()):
        for variant,errors in zip(("grid_audio","grid_top1","grid_multi","audio_gated"),models):
            stats.append(dict(condition=condition,room=room,recording=recording,variant=variant,n_target=n,
                              n_paired=paired,no_output_fraction=1-paired/n,
                              hit_at_15_fraction=float(np.mean(np.asarray(errors)<=15)) if paired else np.nan,
                              p95_error_deg=float(np.percentile(errors,95)) if paired else np.nan))
    save_csv(dest/"grid-secondary-by-recording.csv",stats)
    save_json(dest/"checks.json",checks)
    print(checks,flush=True)


if __name__=="__main__":
    main()
