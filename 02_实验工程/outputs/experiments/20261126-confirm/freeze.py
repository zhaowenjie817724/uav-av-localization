"""Create/verify the local protocol freeze and package only explicitly enumerated research inputs.

Usage: python freeze.py create|verify|package|verify-returned
"""
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import frozen


def inputs():
    paths=set(frozen.HERE.glob('*.py')) | set(frozen.HERE.glob('*.sh')) | set(frozen.HERE.glob('*.md'))
    paths.update(frozen.HERE/n for n in ('release.json','server-config.example.json','dev/reference-selection.json',
                                        'dev/reference-tuning.csv','requirements-confirm.txt'))
    paths.update(frozen.PROJECT.glob('scripts/*.py'))
    paths.update(frozen.PROJECT.glob('configs/*.json'))
    paths.update(frozen.PROJECT.glob('data/processed/features/*/*/*.npz'))
    paths.update(frozen.PROJECT/n for n in ('data/processed/recordings.csv','outputs/audit/archives.json',
                                          'data/archives/STARSS23/metadata_dev.zip'))
    paths.update(frozen.RUN/n for n in ('grid.py','association.py','grid-dev/selection.json'))
    paths.add(frozen.EXPERIMENTS/'20261126-grid2/grid2.py')
    paths.update(frozen.BASELINE/n for n in ('run_baseline.py','run_fast.py','run_quick.py','protocol.md','protocol.frozen-at'))
    for root in ('evidence/models','closeout-evidence/models'):
        paths.update((frozen.BASELINE/root).glob('*/*/*.pth'))
        paths.update((frozen.BASELINE/root).glob('*/*/*_speech/*.npy'))
    upstream=frozen.EXPERIMENTS/'_upstream/avseld-d712445'
    for pattern in ('*.py','*.json','*.txt','*.md'):
        paths.update(p for p in upstream.rglob(pattern) if '.git' not in p.relative_to(upstream).parts)
    paths.update(p for p in upstream.glob('LICENSE*') if p.is_file())
    paths.add(frozen.WORKSPACE/'requirements.txt')
    paths.add(frozen.WORKSPACE/'data/archives/STARSS23-v1.2/README.md')
    paths.update((frozen.HERE/'literature').glob('*'))
    paths.update((frozen.HERE/'analysis').glob('*.csv'))
    paths.update((frozen.HERE/'analysis').glob('*.png'))
    paths.update((frozen.HERE/'analysis').glob('*.svg'))
    for stage in ('dev','formal'):
        paths.update((frozen.HERE/stage).glob('*.csv'))
        paths.add(frozen.HERE/stage/'tracks.sha256')
    return sorted(paths)


def local_checks():
    if frozen.REHEARSAL or frozen.OUT!=frozen.HERE:
        raise RuntimeError('Create the freeze with CONFIRM_REHEARSAL and CONFIRM_RESULTS unset')
    if any((frozen.EVAL_ARCHIVES/n).exists() for n in frozen.EVAL_MD5):
        raise RuntimeError('Real evaluation metadata already exists before the local freeze')
    for path in frozen.HERE.glob('*.py'):
        ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
    for path in frozen.HERE.glob('*.md'):
        for target in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
            if '://' not in target and not (path.parent/target.split('#')[0]).exists():
                raise FileNotFoundError(f'Broken documentation link: {path.name}: {target}')
    completed=[]
    for argv in ([sys.executable,'-B','-m','unittest','-v','test_confirm'],[sys.executable,'-B','methods.py'],
                 [sys.executable,'-B','stats.py']):
        result=subprocess.run(argv,cwd=frozen.HERE,capture_output=True,text=True,timeout=180)
        completed.append(dict(argv=argv,returncode=result.returncode,output=result.stdout+result.stderr))
        if result.returncode:
            raise RuntimeError(result.stdout+result.stderr)
    latest=json.loads((frozen.HERE/'verification/latest-rehearsal.json').read_text(encoding='utf-8'))
    result=frozen.HERE/latest['path']/'verified.json'
    if frozen.sha256(result)!=latest['verified_sha256']:
        raise ValueError('Rehearsal report changed')
    evidence=json.loads(result.read_text(encoding='utf-8'))
    if evidence['status']!='passed' or not evidence['fixture_only']:
        raise ValueError('Rehearsal has not passed')
    for name,digest in evidence['code_sha256'].items():
        if frozen.sha256(frozen.HERE/name)!=digest:
            raise ValueError(f'{name} changed after the latest rehearsal')
    for name in ('score-audit.json','snr-audit.json'):
        if json.loads((frozen.HERE/'verification'/name).read_text())['status']!='passed':
            raise ValueError(f'Failed audit: {name}')
    report=dict(status='passed',checked_utc=datetime.now(timezone.utc).isoformat(),checks=completed,
                rehearsal=latest,real_evaluation_metadata_present=False,
                limitations=['Remote GPU execution and original-cache equality must be checked after boot.'])
    (frozen.HERE/'verification/local-checks.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return result


def create():
    if frozen.FREEZE.exists() or (frozen.HERE/'frozen-at.json').exists():
        raise FileExistsError('The protocol is already frozen')
    rehearsal=local_checks()
    files=inputs()
    files+=sorted((frozen.HERE/'verification').glob('*.json'))+[rehearsal]
    files=sorted(set(files))
    lines=[]
    for path in files:
        if not path.is_file() or not path.resolve().is_relative_to(frozen.WORKSPACE):
            raise ValueError(f'Invalid freeze input: {path}')
        relative=Path(os.path.relpath(path,frozen.HERE)).as_posix()
        lines.append(f'{frozen.sha256(path)}  {relative}\n')
    with frozen.FREEZE.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(''.join(lines))
    report=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),files=len(files),
                manifest_sha256=frozen.sha256(frozen.FREEZE),evaluation_labels_obtained=False,
                primary_baseline='C',rehearsal=str(rehearsal.relative_to(frozen.HERE)))
    with (frozen.HERE/'frozen-at.json').open('x',encoding='utf-8') as stream:
        json.dump(report,stream,indent=2)
    frozen.verify_freeze()
    print(json.dumps(report,indent=2))


def package():
    frozen.verify_freeze()
    target=frozen.HERE/'deployment.tar.gz'
    if target.exists():
        raise FileExistsError(target)
    files=[frozen.HERE/line.split(maxsplit=1)[1] for line in frozen.FREEZE.read_text(encoding='utf-8').splitlines()]
    files.extend([frozen.FREEZE,frozen.HERE/'frozen-at.json'])
    entries={}
    with tarfile.open(target,'x:gz',compresslevel=1,dereference=True) as archive:
        for path in files:
            resolved=path.resolve()
            name=resolved.relative_to(frozen.WORKSPACE).as_posix()
            if name in entries:
                raise ValueError(f'Duplicate bundle member: {name}')
            archive.add(resolved,arcname=name,recursive=False)
            entries[name]=frozen.sha256(resolved)
    with tarfile.open(target,'r:gz') as archive:
        members=archive.getmembers()
        if len(members)!=len(entries):
            raise ValueError('Package inventory differs')
        for member in members:
            if not member.isfile() or hashlib.file_digest(archive.extractfile(member),'sha256').hexdigest()!=entries[member.name]:
                raise ValueError(f'Package checksum mismatch: {member.name}')
    (frozen.HERE/'deployment.sha256').write_text(f'{frozen.sha256(target)}  {target.name}\n',encoding='utf-8')
    report=dict(status='passed',archive=target.name,files=len(entries),size_bytes=target.stat().st_size,
                sha256=frozen.sha256(target))
    (frozen.HERE/'verification/deployment.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


def verify_returned():
    root=frozen.RETURNED
    entries={}
    for line in (root/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        digest,name=line.split(maxsplit=1)
        path=(root/name).resolve()
        if name in entries or not path.is_relative_to(root.resolve()) or frozen.sha256(path)!=digest:
            raise ValueError(f'Invalid returned file: {name}')
        entries[name]=digest
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p.name!='SHA256SUMS'}
    if actual!=set(entries):
        raise ValueError('Returned manifest does not cover every file')
    print('Returned files verified:',len(entries))


if __name__=='__main__':
    action,=sys.argv[1:]
    if action=='verify':
        frozen.verify_freeze()
        report=json.loads((frozen.HERE/'frozen-at.json').read_text())
        if frozen.sha256(frozen.FREEZE)!=report['manifest_sha256']:
            raise ValueError('Freeze manifest differs from the timestamp record')
        print('Frozen protocol and inputs verified:',report['files'],'files')
    else:
        {'create':create,'package':package,'verify-returned':verify_returned}[action]()
