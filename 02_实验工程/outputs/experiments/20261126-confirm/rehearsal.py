"""Exercise the evaluation workflow using three development clips, never real evaluation data.

Every fake C/N/A/B output is copied from an existing development prediction. The results are
software fixtures, not scientific comparisons. Run: python rehearsal.py <new-output-directory>.
"""
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

import frozen


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    archives, returned = out / 'archives', out / 'returned'
    archives.mkdir()
    returned.mkdir()
    records = frozen.recordings('dev')
    selected = [next(rec for rec, row in records.items() if row['room'] == room)
                for room in ('room2', 'room8', 'room15')]
    labels = io.BytesIO()
    index, mapping = [], ['Evaluation filename -> original filename']
    with ZipFile(labels, 'w', ZIP_DEFLATED) as z:
        for number, rec in enumerate(selected, 1):
            alias = f'mix{number:03d}'
            index.append(dict(recording=alias, audio_member=f'mic_eval/{alias}.wav',
                              video_member=f'video_eval/{alias}.mp4'))
            mapping.append(f'{alias}.wav -> {rec}.wav')
            folder = returned / 'eval-features' / alias
            folder.mkdir(parents=True)
            data = frozen.cached('dev', rec)
            # Freeze the first 20 seconds: sufficient for padding, missing observations and time-grid checks.
            for condition, arrays in data.items():
                trimmed = {key: value[:100] for key, value in arrays.items()}
                np.savez_compressed(folder / f'{condition}.npz', **trimmed)
                if condition in ('clean', 'occlusion'):
                    visual = returned / 'yolox/eval' / condition
                    visual.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(visual / f'{alias}.npz', frame=trimmed['frame'], cand_geom=trimmed['cand_geom'])
            original = frozen.baseline_outputs('dev', rec, 'clean')
            for family in frozen.EVAL_FAMILIES:
                for seed in frozen.SEEDS:
                    for condition in frozen.CONDITIONS:
                        folder = returned / f'models/{family}_s{seed}/fixture/pred_E_{condition}_0020000_speech'
                        folder.mkdir(parents=True, exist_ok=True)
                        np.save(folder / f'{alias}.npy', original[f'X_s{seed}'][..., :200])
            with ZipFile(frozen.PROJECT / 'data/archives/STARSS23/metadata_dev.zip') as source:
                z.writestr(f'metadata_eval/{alias}.csv', source.read(records[rec]['label_member']))
    with (returned / 'eval-index.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(index[0]))
        writer.writeheader()
        writer.writerows(index)
    sealed = {'metadata_eval.zip': labels.getvalue(),
              'metadata_eval_map_to_original_filenames.txt': ('\n'.join(mapping) + '\n').encode()}
    (archives / 'md5.json').write_text(json.dumps({n: hashlib.md5(v).hexdigest() for n, v in sealed.items()}), encoding='utf-8')
    env = {**os.environ, 'CONFIRM_REHEARSAL': str(out), 'PYTHONUTF8': '1'}

    def invoke(script, *args, expected_failure=False):
        result = subprocess.run([sys.executable, '-B', str(frozen.HERE / script), *args],
                                cwd=frozen.HERE, env=env, text=True, capture_output=True, timeout=300)
        if (result.returncode != 0) != expected_failure:
            raise RuntimeError(result.stdout + result.stderr)
        (out / f'{script}-{len(list(out.glob("*.log")))}.log').write_text(result.stdout + result.stderr, encoding='utf-8')
        return result

    # The label gate rejects even a valid fixture label archive before any trajectories exist.
    (archives / 'metadata_eval.zip').write_bytes(sealed['metadata_eval.zip'])
    rejected = invoke('tracks.py', 'eval', expected_failure=True)
    assert 'before the trajectories' in rejected.stderr
    (archives / 'metadata_eval.zip').unlink()
    invoke('tracks.py', 'eval')
    for name, content in sealed.items():
        (archives / name).write_bytes(content)
    invoke('score.py', 'eval')
    rejected = invoke('score.py', 'eval', expected_failure=True)
    assert 'scored once' in rejected.stderr
    result = json.loads((out / 'eval/confirmation.json').read_text(encoding='utf-8'))
    report = dict(status='passed', completed_utc=datetime.now(timezone.utc).isoformat(),
                  fixture_only=True, development_sources=selected,
                  generated_pairs=len(index) * len(frozen.CONDITIONS), baseline_families=list(frozen.EVAL_FAMILIES),
                  primary_baseline=result['baseline_family'], label_gate=True, repeat_score_gate=True,
                  code_sha256={n:frozen.sha256(frozen.HERE/n) for n in
                               ('frozen.py','methods.py','tracks.py','score.py','stats.py','rehearsal.py')},
                  files={str(p.relative_to(out)): frozen.sha256(p) for p in sorted((out / 'eval').iterdir())})
    (out / 'verified.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (frozen.HERE / 'verification/latest-rehearsal.json').write_text(
        json.dumps({'path': str(out.relative_to(frozen.HERE)), 'verified_sha256': frozen.sha256(out / 'verified.json')}, indent=2),
        encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'files'}, indent=2))


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve())
