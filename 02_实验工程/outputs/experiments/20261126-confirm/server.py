"""Bounded server stages for the frozen confirmation experiment.

Run from the preserved workspace layout. No stage fetches evaluation labels.
Use --help and server-config.example.json; start GPU stages only after the local freeze.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf

import frozen
import media
from scripts import features
from scripts.dataset import save_csv, save_json

WORK=frozen.HERE/'server-work'


def command(argv,cwd,log,seconds):
    log.parent.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    print('Running',log.name,flush=True)
    with log.open('x',encoding='utf-8') as stream:
        result=subprocess.run([str(x) for x in argv],cwd=cwd,stdout=stream,stderr=subprocess.STDOUT,
                              env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
                                   'PYTHONUNBUFFERED':'1','OPENCV_FFMPEG_THREADS':'1',
                                   'CONFIRM_PROFILE':str(log.with_suffix('.profile.json'))},timeout=seconds)
    save_json(log.with_suffix('.result.json'),dict(argv=[str(x) for x in argv],elapsed_s=time.monotonic()-start,
                                                 returncode=result.returncode))
    if result.returncode:
        raise RuntimeError(f'Stage failed; inspect {log}')


def config(path):
    cfg=json.loads(Path(path).read_text(encoding='utf-8'))
    for name in ('archives','baseline_checkout','baseline_data','python_avseld','yolox_checkpoint'):
        cfg[name]=Path(cfg[name]).resolve()
        if not cfg[name].exists():
            raise FileNotFoundError(cfg[name])
    return cfg


def media_records(stage):
    return frozen.recordings('eval') if stage=='eval' else {
        rec:row for rec,row in frozen.index().items() if row.get('audio_member') and row.get('video_member')}


def assert_no_eval_labels(cfg):
    for root in (cfg['archives']/'STARSS23-eval',frozen.EVAL_ARCHIVES):
        if any((root/name).exists() for name in frozen.EVAL_MD5):
            raise RuntimeError('Evaluation metadata must stay absent until all trajectories are fixed')


def bootstrap(cfg):
    target=WORK/'avseld'
    if not frozen.sha256(cfg['yolox_checkpoint']).startswith('b4047906'):
        raise ValueError('The YOLOX checkpoint differs from the official b4047906 weight')
    if target.exists() and not (target/'confirmation-bootstrap.json').is_file():
        raise FileExistsError('Incomplete baseline checkout; inspect it before resuming')
    if not target.exists():
        shutil.copytree(cfg['baseline_checkout'],target,
                        ignore=shutil.ignore_patterns('.git','data_dcase2023_task3','mmdetection','__pycache__','*.pth'))
        # argparse validates even unused default file arguments, so retain the upstream list files.
        shutil.copytree(cfg['baseline_checkout']/'data_dcase2023_task3/list_dataset',
                        target/'data_dcase2023_task3/list_dataset')
        (target/'mmdetection').mkdir()
        media.link(cfg['yolox_checkpoint'],target/'mmdetection'/cfg['yolox_checkpoint'].name)
        for name in ('run_baseline.py','run_fast.py','run_quick.py'):
            shutil.copy2(frozen.BASELINE/name,target/name)
        save_json(target/'confirmation-bootstrap.json',dict(
            code={str(p.relative_to(target)):frozen.sha256(p) for p in target.rglob('*.py')},
            checkpoint_sha256=frozen.sha256(cfg['yolox_checkpoint'])))
    else:
        saved=json.loads((target/'confirmation-bootstrap.json').read_text())
        if any(frozen.sha256(target/p)!=digest for p,digest in saved['code'].items()):
            raise ValueError('Baseline checkout changed after bootstrap')
    return target


def prepare(cfg):
    assert_no_eval_labels(cfg)
    archives=cfg['archives']/'STARSS23-eval'
    release=json.loads((frozen.HERE/'release.json').read_text(encoding='utf-8'))
    for name in ('mic_eval.zip','video_eval.zip'):
        path=archives/name
        expected=release['files'][name]
        with path.open('rb') as stream:
            actual=hashlib.file_digest(stream,'md5').hexdigest()
        if actual!=expected['md5'] or path.stat().st_size!=expected['size']:
            raise ValueError(f'Published media checksum mismatch: {name}')
    rows=media.evaluation_index(archives)
    save_csv(frozen.RETURNED/'eval-index.csv',rows)
    media.extraction_view(WORK/'eval-input',archives,cfg['archives'])
    bootstrap(cfg)
    for family in ('A','B'):
        for seed in frozen.SEEDS:
            candidates=list((frozen.BASELINE/'evidence/models'/f'{family}_s{seed}').glob('*/params_*_0020000.pth'))
            checkpoint,=candidates
            media.link(checkpoint,frozen.RETURNED/'models'/f'{family}_s{seed}'/checkpoint.parent.name/checkpoint.name)
    save_json(WORK/'prepared.json',dict(evaluation_recordings=len(rows),media_checksums='published MD5 verified'))


def preflight(cfg):
    assert_no_eval_labels(cfg)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the frozen visual extractor')
    if shutil.disk_usage(WORK).free < cfg['minimum_free_gib']*1024**3:
        raise RuntimeError('Insufficient free disk for baseline rendering and outputs')
    rows=[]
    for rec in ('fold4_room2_mix001','fold4_room8_mix001'):
        record=frozen.recordings('dev')[rec]
        opt=frozen.settings(rec,frozen.config('dev'))
        extracted=features.extract_recording(cfg['archives'],record,step_frames=2,max_seconds=None,
                                             conditions=list(frozen.CONDITIONS),settings=opt)
        cached=frozen.cached('dev',rec)
        for condition,data in extracted.items():
            if data.keys()!=cached[condition].keys():
                raise ValueError('Cached feature schema differs')
            for key,value in data.items():
                previous=cached[condition][key]
                same=np.array_equal(value,previous,equal_nan=True)
                rows.append(dict(recording=rec,condition=condition,array=key,identical=same))
        if not all(row['identical'] for row in rows):
            save_csv(WORK/'preflight-arrays.csv',rows)
            raise ValueError('Re-extraction differs from frozen cache; stop and investigate before the evaluation set')
    save_csv(WORK/'preflight-arrays.csv',rows)
    save_json(WORK/'preflight-passed.json',dict(arrays=len(rows),device=torch.cuda.get_device_name(),
                                              torch_version=torch.__version__))


def extract(cfg):
    if not (WORK/'preflight-passed.json').exists():
        raise RuntimeError('Run preflight before evaluation extraction')
    start=time.monotonic()
    import torch
    torch.cuda.reset_peak_memory_stats()
    cfg_features=frozen.config('eval')
    for rec,row in frozen.recordings('eval').items():
        if time.monotonic()-start>cfg['stage_timeout_seconds']:
            raise TimeoutError('Evaluation extraction budget exhausted')
        folder=frozen.RETURNED/'eval-features'/rec
        complete=folder/'complete.json'
        if complete.exists():
            saved=json.loads(complete.read_text())
            if any(frozen.sha256(folder/n)!=h for n,h in saved['sha256'].items()):
                raise ValueError(f'Changed feature cache: {rec}')
            continue
        if folder.exists():
            raise FileExistsError(f'Incomplete extraction must be inspected: {folder}')
        tick=time.monotonic()
        data=features.extract_recording(WORK/'eval-input/archives',row,step_frames=2,max_seconds=None,
                                       conditions=list(frozen.CONDITIONS),settings=frozen.settings(rec,cfg_features))
        folder.mkdir(parents=True)
        for condition,arrays in data.items():
            np.savez_compressed(folder/f'{condition}.npz',**arrays)
        save_json(complete,dict(seconds=time.monotonic()-tick,
                               sha256={p.name:frozen.sha256(p) for p in folder.glob('*.npz')}))
        print('Extracted',rec,flush=True)
    save_json(WORK/'extract-timing.json',dict(seconds=time.monotonic()-start,
                                           peak_cuda_bytes=torch.cuda.max_memory_allocated()))


def resized_video(cfg,stage,rec,row):
    if stage!='eval':
        path=cfg['baseline_data']/row['video_member'].replace('video_dev/','video_360x180_dev/')
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    path=WORK/'video360'/f'{rec}.mp4'
    if path.exists():
        return path
    original=WORK/'video-original'/f'{rec}.mp4'
    original.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(cfg['archives']/'STARSS23-eval/video_eval.zip') as z, z.open(row['video_member']) as src, original.open('xb') as dst:
        shutil.copyfileobj(src,dst)
    path.parent.mkdir(parents=True,exist_ok=True)
    command([cfg['python_avseld'],frozen.HERE/'resize_one.py',original,path],WORK/'avseld',
            WORK/'logs'/f'resize-{rec}.log',cfg['job_timeout_seconds'])
    return path


def render(cfg,stage):
    start=time.monotonic()
    records=media_records(stage)
    source=cfg['archives']/('STARSS23-eval/mic_eval.zip' if stage=='eval' else 'STARSS23/mic_dev.zip')
    target=WORK/'media'/stage
    for rec,row in records.items():
        if time.monotonic()-start>cfg['stage_timeout_seconds']:
            raise TimeoutError('Rendering budget exhausted')
        manifest=target/'manifests'/f'{rec}.json'
        if manifest.exists():
            saved=json.loads(manifest.read_text())
            for kind,subdir,extension in [('waveform','mic','wav'),('video','video_360x180','mp4')]:
                if any(frozen.sha256(target/c/subdir/f'{rec}.{extension}')!=digest
                       for c,digest in saved[kind+'_sha256'].items()):
                    raise ValueError(f'Changed rendered inputs: {rec}')
            continue
        chosen='eval' if stage=='eval' else ('dev' if row['room'] in frozen.RESERVED_ROOMS else 'formal')
        opt=frozen.settings(rec,frozen.config(chosen))
        video=resized_video(cfg,stage,rec,row)
        _,report=media.render(cfg['archives'],source,row['audio_member'],video,rec,target,opt)
        save_json(manifest,report)
        print('Rendered',stage,rec,flush=True)
    if stage=='development':
        for rec,row in records.items():
            with ZipFile(cfg['archives']/'STARSS23/metadata_dev.zip') as z:
                text=z.read(row['label_member'])
            path=target/'clean/metadata'/f'{rec}.csv'
            path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():
                path.write_bytes(text)
            elif path.read_bytes()!=text:
                raise ValueError('Changed development metadata')


def write_list(name,paths):
    target=WORK/'lists'/f'{name}.txt'
    target.parent.mkdir(parents=True,exist_ok=True)
    if not paths or any(not Path(p).is_file() for p in paths):
        raise ValueError(f'Incomplete input list: {name}')
    text=''.join(str(Path(p).resolve())+'\n' for p in paths)
    if target.exists() and target.read_text()!=text:
        raise ValueError(f'List changed: {target}')
    target.write_text(text,encoding='utf-8')
    return target


def checkpoint(tag):
    paths=list((frozen.RETURNED/'models'/tag).glob('*/params_*_0020000.pth'))
    if len(paths)!=1:
        raise ValueError(f'Expected one final checkpoint for {tag}, found {len(paths)}')
    return paths[0]


def train(cfg):
    start=time.monotonic()
    target=WORK/'media/development'
    records=media_records('development')
    if len(records)!=156:
        raise ValueError('All 156 paired development recordings are required for C and N')
    clean=[target/'clean/mic'/f'{rec}.wav' for rec in records]
    augmented=[]
    for rec in records:
        wav=target/'augmentation/mic'/f'{rec}.wav'
        if not wav.exists():
            original,rate=sf.read(target/'clean/mic'/f'{rec}.wav',dtype='float32',always_2d=True)
            pool=('n116','n117','n118','n119','n120')
            opt={**features.DEFAULTS,'noise_id':pool[int(frozen.fingerprint(rec)[:8],16)%len(pool)],'mix_to_noise_db':15.}
            value,report=media.noisy_audio(cfg['archives'],rec,original,rate,opt)
            wav.parent.mkdir(parents=True,exist_ok=True)
            sf.write(wav,value,rate,subtype='FLOAT')
            save_json(target/'augmentation/manifests'/f'{rec}.json',{**report,'sha256':frozen.sha256(wav)})
        media.link(target/'clean/metadata'/f'{rec}.csv',target/'augmentation/metadata'/f'{rec}.csv')
        media.link(target/'clean/video_360x180'/f'{rec}.mp4',target/'augmentation/video_360x180'/f'{rec}.mp4')
        augmented.append(wav)
    for family,paths in [('C',clean),('N',clean+augmented)]:
        listing=write_list(f'{family}_train',paths)
        # The upstream SELD scorer expects metadata_dev/<split>/*.csv. Keep its monitor on
        # two original clean training recordings, with the original directory hierarchy.
        monitor=write_list(f'{family}_monitor',[cfg['baseline_data']/records[rec]['audio_member']
                                              for rec in list(records)[:2]])
        for seed in frozen.SEEDS:
            tag=f'{family}_s{seed}'
            folder=frozen.RETURNED/'models'/tag
            if folder.exists():
                checkpoint(tag)  # Only already completed training may be skipped.
                continue
            remaining=cfg['training_budget_seconds']-(time.monotonic()-start)
            if remaining<=0:
                raise TimeoutError('Training phase budget exhausted')
            folder.mkdir(parents=True)
            command([cfg['python_avseld'],frozen.HERE/'profile_baseline.py','run_baseline.py','-train','-val','-m',folder,'-rs',seed,
                     '-twt',listing,'-valwt',monitor,'-b','16','-s','5000','-i','20000'],WORK/'avseld',
                    WORK/'logs'/f'train-{tag}.log',min(remaining,cfg['training_job_timeout_seconds']))
            checkpoint(tag)


def infer(cfg,stage,selected=None):
    start=time.monotonic()
    records=media_records(stage)
    families=selected or (frozen.EVAL_FAMILIES if stage=='eval' else ('A','B'))
    if stage!='eval' and set(families)-{'A','B'}:
        raise ValueError('C and N saw development rooms and cannot be used for held-out development inference')
    conditions=frozen.CONDITIONS if stage=='eval' else ('noise','occlusion','both')
    for family in families:
        names=[rec for rec in records if stage=='eval' or rec.startswith('fold4_' if family=='A' else 'fold3_')]
        for seed in frozen.SEEDS:
            tag=f'{family}_s{seed}'
            model=checkpoint(tag)
            for condition in conditions:
                key=f'E_{condition}' if stage=='eval' else f'P{family}_{condition}'
                listing=write_list(key,[WORK/'media'/stage/condition/'mic'/f'{rec}.wav' for rec in names])
                output=model.parent/f'pred_{key}_0020000_speech'
                if output.exists():
                    if {p.stem for p in output.glob('*.npy')}==set(names):
                        continue
                    raise FileExistsError(f'Incomplete inference output: {output}')
                remaining=cfg['stage_timeout_seconds']-(time.monotonic()-start)
                if remaining<=0:
                    raise TimeoutError('Inference phase budget exhausted')
                command([cfg['python_avseld'],frozen.HERE/'profile_baseline.py','run_quick.py','-eval','-rs',seed,'-evalwt',listing,'-em',model],
                        WORK/'avseld',WORK/'logs'/f'infer-{tag}-{key}.log',min(remaining,cfg['job_timeout_seconds']))
                if {p.stem for p in output.glob('*.npy')}!=set(names):
                    raise ValueError(f'Missing predictions: {tag} {key}')


def yolox(cfg,stage):
    command([cfg['python_avseld'],frozen.HERE/'export_yolox.py','--stage',stage,'--work',WORK,
             '--project',frozen.PROJECT,'--returned',frozen.RETURNED,'--checkpoint',cfg['yolox_checkpoint']],
            WORK/'avseld',WORK/'logs'/f'yolox-{stage}.log',cfg['stage_timeout_seconds'])


def recheck(cfg):
    """Finish the 119 missing B original/quick comparisons using development metadata only."""
    rows=[]
    for seed in frozen.SEEDS:
        tag=f'B_s{seed}'
        model=checkpoint(tag)
        quick={p.stem:p for p in (frozen.BASELINE/'evidence/models'/tag).glob('*/pred_B_quick_0020000_speech/*.npy')}
        original={p.stem:p for p in (frozen.BASELINE/'closeout-evidence/models'/tag).glob('*/pred_B_test_0020000_speech/*.npy')}
        missing=sorted(quick.keys()-original.keys())
        if missing:
            # Original scoring requires metadata, so use the original dataset tree and the original wrapper.
            records=media_records('development')
            listing=write_list(f'B_original_missing_s{seed}',[cfg['baseline_data']/records[rec]['audio_member'] for rec in missing])
            command([cfg['python_avseld'],frozen.HERE/'profile_baseline.py','run_baseline.py','-eval','-rs',seed,
                     '-evalwt',listing,'-em',model],WORK/'avseld',WORK/'logs'/f'recheck-{tag}.log',cfg['job_timeout_seconds'])
            original.update({p.stem:p for p in (model.parent/f'pred_{listing.stem}_0020000_speech').glob('*.npy')})
        if set(quick)-set(original):
            raise ValueError('Missing original outputs after recheck')
        for rec,path in quick.items():
            a,b=np.load(path,allow_pickle=False),np.load(original[rec],allow_pickle=False)
            equal=np.array_equal(a,b,equal_nan=True)
            rows.append(dict(seed=seed,recording=rec,identical=equal,was_missing=rec in missing))
            if not equal:
                save_csv(frozen.RETURNED/'recheck-B.csv',rows)
                raise ValueError(f'Original and quick predictions differ: {tag} {rec}')
    save_csv(frozen.RETURNED/'recheck-B.csv',rows)


def export(cfg):
    for name in ('logs','extract-timing.json','preflight-arrays.csv','preflight-passed.json'):
        source=WORK/name
        target=frozen.RETURNED/'server-evidence'/name
        if source.is_dir():
            shutil.copytree(source,target,dirs_exist_ok=True)
        elif source.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,target)
    paths=sorted(p for p in frozen.RETURNED.rglob('*') if p.is_file() and p.name!='SHA256SUMS')
    (frozen.RETURNED/'SHA256SUMS').write_text(''.join(f'{frozen.sha256(p)}  {p.relative_to(frozen.RETURNED).as_posix()}\n'
                                                   for p in paths),encoding='utf-8')
    print('Export inventory:',len(paths),'files')


def benchmark(cfg):
    import methods
    rows=[]
    first=next(iter(frozen.recordings('eval')))
    warm=frozen.cached('eval',first,['clean'])['clean']
    methods.estimate(warm['frame'][:50],warm['audio'][:50],methods.acoustic(warm['audio'][:50]),methods.RESET_RATE)
    for rec in frozen.recordings('eval'):
        for condition,data in frozen.cached('eval',rec).items():
            start=time.perf_counter()
            likelihood=methods.acoustic(data['audio'])*methods.visual(data['cand_geom'])
            prediction=methods.estimate(data['frame'],data['audio'],likelihood,methods.RESET_RATE)
            elapsed=time.perf_counter()-start
            if np.isinf(prediction).any():
                raise ValueError('Non-finite filter prediction')
            rows.append(dict(recording=rec,condition=condition,device='cpu',workers=1,frames=len(prediction),
                             seconds=elapsed,observation_span_s=.1*(data['frame'][-1]+1)))
    save_csv(frozen.RETURNED/'filter-timing.csv',rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','preflight','extract','render','train','infer','yolox','recheck','benchmark','export'))
    parser.add_argument('--config',required=True)
    parser.add_argument('--stage',choices=('development','eval'),default='eval')
    parser.add_argument('--families',nargs='+',choices=frozen.EVAL_FAMILIES)
    args=parser.parse_args()
    frozen.verify_freeze()
    cfg=config(args.config)
    WORK.mkdir(exist_ok=True)
    assert_no_eval_labels(cfg)
    if args.action!='prepare':
        bootstrap(cfg)
    if args.action=='infer':
        return infer(cfg,args.stage,args.families)
    if args.action in ('render','yolox'):
        return globals()[args.action](cfg,args.stage)
    return globals()[args.action](cfg)


if __name__=='__main__':
    main()
