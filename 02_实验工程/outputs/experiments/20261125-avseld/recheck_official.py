"""Recompute the official SELD metrics from saved event CSVs and release annotations."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parent
CODE = ROOT / "closeout-evidence/avseld"
sys.path.insert(0, str(CODE))
from dcase2022_task3_seld_metrics import cls_compute_seld_results, parameters


def main():
    annotation_zip = ROOT.parents[2] / "data/archives/STARSS23/metadata_dev.zip"
    with annotation_zip.open("rb") as stream:
        assert hashlib.file_digest(stream, "md5").hexdigest() == "e73af95a6d5f3f7e009ac6a70804f44a"
    expected = {Path(line.strip()).stem for line in
                (ROOT / "closeout-evidence/lists/official_devtest.txt").read_text().splitlines() if line.strip()}
    assert len(expected) == 78
    summary = []
    with tempfile.TemporaryDirectory(prefix="starss-official-metadata-") as tmp:
        directory = Path(tmp)
        with ZipFile(annotation_zip) as archive:
            for name in archive.namelist():
                if not name.endswith(".csv"):
                    continue
                path = (directory / name).resolve()
                path.relative_to(directory.resolve())
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as src, path.open("wb") as dest:
                    shutil.copyfileobj(src, dest)
        location = next(directory.rglob("fold4_room15_mix001.csv")).parent.parent
        params = parameters.get_params()
        calculator = cls_compute_seld_results.ComputeSELDResults(params, ref_files_folder=str(location))
        for seed in range(3):
            path, = (ROOT / "closeout-evidence/models" / f"A_s{seed}").glob("*/pred_official_fast_0020000")
            assert {p.stem for p in path.glob("*.csv")} == expected
            er, f, le, lr, seld, _ = calculator.get_SELD_Results(str(path))
            result = dict(seed=seed, files=78, ER=float(er), F_percent=100*float(f), LE_deg=float(le),
                          LR_percent=100*float(lr), SELD_error=float(seld))
            logged = (path.parent / "result_official_fast_0020000.txt").read_text().splitlines()[2].split()[1:]
            np.testing.assert_allclose([er, f, le, lr, seld], list(map(float, logged)), atol=.00501, rtol=0)
            summary.append(result)
            print(result, flush=True)
    output = ROOT / "support-audit"
    output.mkdir(exist_ok=True)
    with (output / "official-recomputed.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
