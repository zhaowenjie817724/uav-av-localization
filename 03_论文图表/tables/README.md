# Table sources and regeneration

Run `python make_tables.py` from this directory or pass the script's full path. Python 3.10+ and pandas are required. All inputs are included under `source-data/`; `manifest.json` records original result paths, SHA-256 checksums, source row counts, table mappings and aggregation rules. Existing snapshots are not overwritten, and a checksum mismatch stops regeneration.

The six `.tex` files contain table bodies only. They require `booktabs` and can be included inside a `table` environment using `\centering\small\input{tables/performance.tex}`. They use the available `\linewidth`, without image scaling or reduced font sizes. All six compiled at both 126 mm and 119 mm text width with 9 pt text and no overfull boxes; the rendered pages were inspected for collisions and clipping.

## Abbreviations

- G: SRP-PHAT acoustic circular grid filter.
- G+1: single-candidate visual grid filter.
- G+V: equal-weight multi-candidate visual grid filter.
- G+M: motion-weighted multi-candidate grid filter.
- C: baseline audio-visual network; N: noise-augmented version. Three seeds are averaged within recording.
- S: pretrained acoustic network; S+T: temporal grid filter without vision.
- +V: equal-weight visual posterior correction. FRCNN denotes Faster R-CNN; YOLOX denotes YOLOX-tiny.
- PDA: probabilistic data association.

`performance.tex` cells contain MAE in degrees / the percentage of scored frames within 15 degrees, with recordings weighted equally. `calibration.tex` uses room-equal coverage and width; the rotor-noise columns use condition-specific calibration. `communication.tex` cells contain room-equal coverage (%) / arc width (degrees). Its byte count is the encoded vector per room, estimator, target and calibration scope, excluding cryptographic and transport overhead.

In `comparisons.tex`, Rooms is the number of rooms whose paired error decreased. In `width.tex`, it is the number whose arc narrowed. Width differences are recording-equal, with whole-room sign-flip inference, at the same nominal target; observed coverage is not matched. `ablation.tex` preserves the source direction G+V minus comparator, so a negative difference favours G+V.

## Source discrepancies resolved in favour of CSV results

Some hit rates in the narrative results-summary Markdown differ from the supplied CSVs. The generated tables retain CSV values without manual adjustment. For example, C under rotor noise is 31.0%, not 31.3%; C+V is 44.7%, not 45.0%; G+1 under unperturbed conditions is 51.4%, not 51.5%. The original table generator also reads these same recording CSVs, but rounds hit rates to integers. This version retains one decimal place.
