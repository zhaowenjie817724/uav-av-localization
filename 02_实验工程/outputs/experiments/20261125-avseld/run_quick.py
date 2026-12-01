"""run_fast.py that also skips upstream's event-list assembly and SELD scoring.

Only the raw network outputs saved by run_baseline.py are produced; the CSV files are empty.
"""
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())
import seld_predictor
import seld_validator

seld_predictor.SELDDetector.detect = lambda self, index, time: None
seld_validator.all_seld_eval = lambda *args, **kwargs: (0, 0, 0, 0, 0)
runpy.run_path("run_fast.py", run_name="__main__")
