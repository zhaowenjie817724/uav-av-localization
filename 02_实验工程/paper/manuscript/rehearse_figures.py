"""Layout rehearsal for the figures that gain a panel or a series once the evaluation rooms are scored.

Nothing is read from or written to the result folders of the evaluation rooms (they do not exist yet, and
the scoring refuses to run if they do). Seven of the thirteen inspected rooms stand in for them, in a
temporary folder, only to check that the two-panel and three-series layouts pass the same gates.
The output is a layout test, never a result.

  python rehearse_figures.py [cssp|sivp]
"""
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

import make_figures as mf

sys.path.insert(0, str(mf.RUNS / "20261126-confirm"))
from stats import summary  # noqa: E402

journal = sys.argv[1] if len(sys.argv) > 1 else "cssp"
work = Path(tempfile.mkdtemp(prefix="figure-rehearsal-"))
mf.JOURNAL, mf.PROFILE, mf.OUT = journal, mf.JOURNALS[journal], work / "out"
mf.OUT.mkdir()
mf.read = pd.read_csv                                   # no source hashes for stand-in data

records = pd.read_csv(mf.V4 / "formal/contrasts-recordings.csv")
stand_in = sorted(records.room.unique())[:7]
subset = records[records.room.isin(stand_in)]
effects = [dict(comparison=name, status="confirmatory", confirmed=False,
                **summary(part.to_dict("records"), "delta_deg")) for name, part in subset.groupby("comparison", sort=False)]
for stage, table, frame in (("formal", records, pd.read_csv(mf.V4 / "formal/effects.csv")), ("eval", subset, pd.DataFrame(effects))):
    (work / "v4" / stage).mkdir(parents=True)
    table.to_csv(work / "v4" / stage / "contrasts-recordings.csv", index=False)
    frame.to_csv(work / "v4" / stage / "effects.csv", index=False)
shutil.copytree(mf.EQUAL / "dev", work / "equal/dev")
shutil.copytree(mf.EQUAL / "formal", work / "equal/formal", ignore=shutil.ignore_patterns("*.npz"))
arcs = pd.read_csv(mf.EQUAL / "formal/uncertainty-recordings.csv")
(work / "equal/eval").mkdir()
arcs[arcs.room.isin(stand_in)].to_csv(work / "equal/eval/uncertainty-recordings.csv", index=False)
(work / "strong/formal").mkdir(parents=True)
shutil.copy(mf.STRONG / "formal/contrasts-recordings.csv", work / "strong/formal/contrasts-recordings.csv")

mf.V4, mf.EQUAL, mf.STRONG = work / "v4", work / "equal", work / "strong"
mf.style()
for report in (mf.effects(), mf.coverage()):
    print({key: report[key] for key in ("figure", "width_mm", "height_mm", "legend_failures", "layout_failures", "alignment")})
print("rehearsal output:", mf.OUT)
