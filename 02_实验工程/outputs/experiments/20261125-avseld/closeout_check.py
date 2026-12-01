"""Audit existing predictions without fitting or changing model selection."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def main():
    root=Path.cwd()
    dest=root/"closeout-20261126"
    dest.mkdir(exist_ok=True)
    assert not (dest/"audit.json").exists()
    comparisons=[]
    coverage=[]
    official=[]
    for seed in range(3):
        for direction in ("A","B"):
            folder,=(p for p in (root/"models"/f"{direction}_s{seed}").iterdir() if p.is_dir())
            ref=folder/f"pred_{direction}_test_0020000_speech"
            alt=folder/("pred_official_fast_0020000_speech" if direction=="A" else "pred_B_quick_0020000_speech")
            original={p.name:p for p in ref.glob("*.npy")}
            replacement={p.name:p for p in alt.glob("*.npy")}
            shared=sorted(original.keys() & replacement.keys())
            for name in shared:
                a=np.load(original[name],allow_pickle=False)
                b=np.load(replacement[name],allow_pickle=False)
                assert a.shape==b.shape
                equal=np.array_equal(a,b,equal_nan=True)
                diff=float(np.nanmax(np.abs(a-b)))
                comparisons.append(dict(direction=direction,seed=seed,file=name,equal=bool(equal),max_abs_diff=diff))
                assert equal,(direction,seed,name,diff)
            coverage.append(dict(direction=direction,seed=seed,original=len(original),alternative=len(replacement),
                                 compared=len(shared),original_missing=sorted(replacement.keys()-original.keys())))
        folder,=(p for p in (root/"models"/f"A_s{seed}").iterdir() if p.is_dir())
        result=folder/"result_official_fast_0020000.txt"
        fields=result.read_text().splitlines()[2].split()
        assert fields[0]=="All"
        official.append(dict(seed=seed,ER=float(fields[1]),F=float(fields[2]),LE_deg=float(fields[3]),
                             LR=float(fields[4]),SELD_error=float(fields[5]),
                             speech_files=len(list((folder/"pred_official_fast_0020000_speech").glob("*.npy"))),
                             csv_files=len(list((folder/"pred_official_fast_0020000").glob("*.csv")))))
    for filename,data in (("prediction-equality.csv",comparisons),("official-metrics.csv",official)):
        with (dest/filename).open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)
    report=dict(coverage=coverage,compared=len(comparisons),all_equal=all(r["equal"] for r in comparisons),
                max_abs_diff=max(r["max_abs_diff"] for r in comparisons),official=official)
    (dest/"audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="coverage"}))


if __name__=="__main__":
    main()
