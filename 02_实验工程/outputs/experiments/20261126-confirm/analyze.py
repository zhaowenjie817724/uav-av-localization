"""Development/formal diagnostics and reproduction checks; never selects new settings.

Usage: python analyze.py audit|structure|snr
The SNR curve uses only the twenty development recordings, on the frozen observation grid.
"""
import json
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import frozen
import methods
import score
from scripts.dataset import save_csv, save_json
from scripts import features


def audit():
    old = pd.read_csv(frozen.RUN / 'grid-formal/effects.csv')
    new = pd.read_csv(frozen.HERE / 'formal/effects.csv').set_index(['condition', 'comparison'])
    differences = []
    mapping = dict(grid_audio='grid_audio', gated_audio='kf_audio', multi='grid_multi', top1='grid_top1')
    for row in old.to_dict('records'):
        left, right = row['comparison'].split('_minus_')
        actual = new.loc[row['condition'], mapping[left] + '_minus_' + mapping[right]]
        pairs = [('delta_deg', 'delta_mae_deg'), ('ci_low_deg', 'delta_mae_deg_boot_low'),
                 ('ci_high_deg', 'delta_mae_deg_boot_high'), ('reference_mae_deg', 'reference_mae_deg'),
                 ('method_mae_deg', 'method_mae_deg'), ('rooms', 'rooms'), ('recordings', 'recordings'), ('paired', 'paired')]
        error = max(abs(row[a] - actual[b]) for a, b in pairs)
        if error > 1e-10:
            raise AssertionError((row['comparison'], error))
        differences.append(float(error))
    baseline = pd.read_csv(frozen.BASELINE / 'rescore-local/effects.csv')
    baseline = baseline[(baseline.readout == 'always') & (baseline.scope == 'all') & (baseline.seed == 'mean')]
    baseline_errors = []
    for row in baseline.to_dict('records'):
        if not row['comparison'].startswith(('grid_multi_', 'grid_audio_', 'grid_top1_')):
            continue
        actual = new.loc['clean', row['comparison'] + '@X']
        error = max(abs(row[a] - actual[b]) for a, b in [('delta_deg','delta_mae_deg'),
                    ('ci_low_deg','delta_mae_deg_boot_low'), ('ci_high_deg','delta_mae_deg_boot_high')])
        if error > 1e-10:
            raise AssertionError((row['comparison'], error))
        baseline_errors.append(float(error))
    changes = {}
    for stage in ('dev', 'formal'):
        before = pd.read_csv(frozen.HERE / 'verification/pre-threshold-fix' / stage / 'effects.csv')
        after = pd.read_csv(frozen.HERE / stage / 'effects.csv')
        before, after = [t.set_index(['condition', 'comparison']) for t in (before, after)]
        changes[stage] = {column: float((after[column] - before[column]).abs().max())
                          for column in ('delta_mae_deg', 'delta_hit15_pp', 'delta_gross30_pp')}
    save_json(frozen.HERE / 'verification/score-audit.json', dict(status='passed', grid_comparisons=len(differences),
              max_grid_difference=max(differences), baseline_comparisons=len(baseline_errors),
              max_baseline_difference=max(baseline_errors), threshold_changes_max=changes,
              formal_baseline_hit15_pp=float(new.loc[('clean','grid_multi_minus_baseline@X'),'delta_hit15_pp'])))
    print('Historical MAE effects and bootstrap intervals reproduced:', len(differences), 'grid comparisons,',
          len(baseline_errors), 'baseline comparisons')


def structure():
    rows, switches = [], []
    for stage in ('dev', 'formal'):
        plain, _ = score.tables(stage)
        records = frozen.recordings(stage)
        for rec, row in records.items():
            targets, _ = frozen.labels(stage, row)
            switch = np.array([f for f in sorted(targets) if f-1 in targets and targets[f][0] != targets[f-1][0]])
            for condition, data in frozen.cached(stage, rec).items():
                table = plain[rec, condition]
                target = np.array([targets.get(int(f), (-1,np.nan))[1] for f in table.frame])
                pred = table.grid_multi.to_numpy()
                ok = np.isfinite(target) & np.isfinite(pred)
                if not ok.any():
                    continue
                e = score.error(pred[ok], target[ok])
                candidate = data['cand_geom'][ok]
                to_target = score.error(candidate, target[ok, None])
                to_pred = score.error(candidate, pred[ok, None])
                oracle = np.min(np.where(np.isfinite(to_target), to_target, np.inf), axis=1)
                other = ((to_target > 15 + score.TIE) & (to_pred <= 15 + score.TIE)).any(axis=1)
                gross = e > 30 + score.TIE
                rows.append(dict(stage=stage, room=row['room'], recording=rec, condition=condition, frames=len(e),
                                 mae_deg=float(e.mean()), median_deg=float(np.median(e)),
                                 hit15_pct=100*float((e<=15+score.TIE).mean()), gross30_pct=100*float(gross.mean()),
                                 gross_error_share_pct=100*float(e[gross].sum()/e.sum()) if e.sum() else 0.,
                                 candidate_hit15_pct=100*float((oracle<=15+score.TIE).mean()),
                                 oracle_mae_deg=float(oracle[np.isfinite(oracle)].mean()) if np.isfinite(oracle).any() else np.nan,
                                 candidates_present=int(np.isfinite(oracle).sum()),
                                 other_candidate_gross_pct=100*float(other[gross].mean()) if gross.any() else np.nan))
                if len(switch):
                    frame = table.frame.to_numpy()[ok]
                    pos = np.searchsorted(switch, frame, side='right')-1
                    age = np.where(pos>=0,(frame-switch[np.maximum(pos,0)])*.1,np.nan)
                    for label, low, high in [('0-0.4',0,.4),('0.4-1',.4,1),('1-2',1,2),('2-5',2,5),('over5',5,np.inf)]:
                        selected = np.isfinite(age) & (age>=low if low==0 else age>low) & (age<=high)
                        if selected.any():
                            switches.append(dict(stage=stage, room=row['room'], recording=rec, condition=condition,
                                seconds_after_switch=label, frames=int(selected.sum()), mae_deg=float(e[selected].mean()),
                                gross30_pct=100*float(gross[selected].mean())))
    folder=frozen.HERE/'analysis'
    save_csv(folder/'error-structure-recordings.csv', rows)
    save_csv(folder/'switch-recordings.csv', switches)
    for name, data, groups in [('error-structure',rows,['stage','condition']),
                               ('switch',switches,['stage','condition','seconds_after_switch'])]:
        table=pd.DataFrame(data)
        numeric=[c for c in table.select_dtypes('number').columns if c!='frames']
        result=table.groupby(groups,sort=False)[numeric].mean().reset_index()
        result['recordings']=table.groupby(groups,sort=False).size().to_numpy()
        result.to_csv(folder/f'{name}.csv',index=False)
    print('Error structure saved:', len(rows), 'recording/condition rows')


def snr_one(rec):
    rows=frozen.recordings('dev')
    cfg=frozen.config('dev')
    opt=frozen.settings(rec,cfg)
    archive=frozen.WORKSPACE/'data/archives'
    audio,rate=features._read_audio(archive/'STARSS23/mic_dev.zip',rows[rec]['audio_member'])
    data=frozen.cached('dev',rec,['clean'])['clean']
    targets,_=frozen.labels('dev',rows[rec])
    target=np.array([targets.get(int(f),(-1,np.nan))[1] for f in data['frame']])
    base={**opt,'mix_to_noise_db':15.}
    interference,*_=features._interference(archive,rec,audio,rate,base)
    results=[]
    for db in (-5,0,5,10,15,20,30):
        noise=interference*np.float32(10**((15-db)/20))
        obs=features._sound_observations(audio,rate,data['frame'],opt,noise)
        pred=methods.frozen_filters(data['frame'],obs['audio'],data['cand_geom'])
        for name,angles in pred.items():
            summary=score.describe(target,angles)
            if summary:
                results.append(dict(recording=rec,room=rows[rec]['room'],scene_to_added_noise_db=db,estimator=name,**summary))
    return results


def snr():
    out=frozen.HERE/'analysis/snr-parts'
    out.mkdir(parents=True,exist_ok=True)
    names=list(frozen.recordings('dev'))
    todo=[rec for rec in names if not (out/f'{rec}.csv').exists()]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for rec, rows in zip(todo,pool.map(snr_one,todo)):
            save_csv(out/f'{rec}.csv',rows)
            print('SNR complete:',rec,flush=True)
    data=pd.concat([pd.read_csv(out/f'{rec}.csv') for rec in names],ignore_index=True)
    data.to_csv(out.parent/'snr-recordings.csv',index=False)
    summary=data.groupby(['scene_to_added_noise_db','estimator'],sort=True)[['mae_deg','hit15_pct','gross30_pct']].mean().reset_index()
    summary.to_csv(out.parent/'snr.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(8,3.2),layout='constrained')
    for name,part in summary.groupby('estimator'):
        for ax,metric in zip(axs,['mae_deg','hit15_pct']):
            ax.plot(part.scene_to_added_noise_db,part[metric],marker='o',label=name)
    for ax,label in zip(axs,['Mean absolute error (deg)','Within 15 deg (%)']):
        ax.set(xlabel='Scene / added rotor noise (dB)',ylabel=label)
        ax.grid(alpha=.2)
    axs[0].legend(fontsize=8)
    fig.suptitle('Development rooms only; recordings weighted equally')
    fig.savefig(out.parent/'snr.png',dpi=180)
    fig.savefig(out.parent/'snr.svg')
    plt.close(fig)
    print('SNR curve saved for',len(names),'development recordings')


if __name__=='__main__':
    {'audit':audit,'structure':structure,'snr':snr}[sys.argv[1]]()
