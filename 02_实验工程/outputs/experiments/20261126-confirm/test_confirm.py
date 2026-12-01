"""Regression checks for the confirmation scorer; no evaluation data are used."""
import io
import tempfile
import unittest
import subprocess
from zipfile import ZipFile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import frozen
import score
import media
import cv2
import soundfile as sf
import server


class ScoringTests(unittest.TestCase):
    def test_thresholds_include_15_and_exclude_30_from_gross_errors(self):
        # Include both circular directions and floating-point neighbours of the boundaries.
        degrees = np.array([15., -15., 30., -30., 15.0001, 30.0001, 14.9999])
        for offset in (-1e-12, 0., 1e-12):
            got = score.describe(np.zeros(7), np.deg2rad(degrees + offset))
            self.assertAlmostEqual(got['hit15_pct'], 300 / 7)
            self.assertAlmostEqual(got['gross30_pct'], 100 / 7)
            self.assertAlmostEqual(got['hit15open_pct'], 100 / 7)

    def test_circular_errors_and_paired_missing_values(self):
        target = np.deg2rad([179., -179., 0., 0.])
        test = np.deg2rad([-179., 179., np.nan, 0.])
        reference = np.deg2rad([175., -175., 0., np.nan])
        got = score.compare(target, test, reference)
        self.assertEqual(got['n_paired'], 2)
        self.assertAlmostEqual(got['method_mae_deg'], 2.)
        self.assertAlmostEqual(got['reference_mae_deg'], 4.)
        self.assertAlmostEqual(got['delta_mae_deg'], -2.)
        self.assertIsNone(score.compare(np.array([np.nan]), np.zeros(1), np.zeros(1)))

    def test_serialized_trajectory_preserves_angles_and_checks_hash(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            values = np.array([np.pi / 12, -np.pi / 12, np.pi / 6, 0.12345678901234568])
            plain = pd.DataFrame(dict(recording=['sample'] * 4, condition=['clean'] * 4,
                                      frame=[1, 3, 5, 7], grid_multi=values))
            models = pd.DataFrame(dict(recording=['sample'] * 4, condition=['clean'] * 4,
                                       model=['X_s0'] * 4, frame=[1, 3, 5, 7], baseline=values))
            plain.to_csv(folder / 'trajectories.csv.gz', index=False)
            models.to_csv(folder / 'baseline-tracks.csv.gz', index=False)
            names = ('trajectories.csv.gz', 'baseline-tracks.csv.gz')
            (folder / 'tracks.sha256').write_text(
                ''.join(f'{frozen.sha256(folder / n)}  {n}\n' for n in names), encoding='utf-8')
            with patch.object(frozen, 'folder', return_value=folder):
                loaded, baseline = score.tables('dev')
                np.testing.assert_array_equal(loaded['sample', 'clean'].grid_multi, values)
                np.testing.assert_array_equal(baseline['sample', 'clean']['X_s0'].baseline, values)
                with (folder / names[0]).open('ab') as stream:
                    stream.write(b'changed')
                with self.assertRaisesRegex(ValueError, 'hash'):
                    score.tables('dev')

    def test_fixed_sequence_stops_at_first_failed_comparison(self):
        table = {}
        for i, (test, reference, metric) in enumerate(score.SEQUENCE):
            comparison = f'{test}_minus_{reference}'.replace('@', '@C')
            row = table.setdefault(comparison, dict(condition='clean', comparison=comparison, rooms=7))
            row.update({metric: score.METRICS[metric], metric + '_p': .2 if i == 1 else .01,
                        metric + '_low': -2., metric + '_high': 2., metric + '_rooms_better': 6})
        got = score.sequence(list(table.values()), ['C'])
        self.assertEqual([s['comparison'] for s in got['steps']],
                         ['grid_multi_minus_grid_audio', 'stack_multi@C_minus_baseline@C',
                          'grid_multi_minus_baseline@C', 'grid_multi_minus_grid_top1',
                          'grid_multi_minus_baseline@C'])
        self.assertEqual([s['tested'] for s in got['steps']], [True, True, False, False, False])
        self.assertEqual([s['confirmed'] for s in got['steps']], [True, False, False, False, False])


class MetadataTests(unittest.TestCase):
    def test_all_documented_label_layouts(self):
        examples = {
            'development': '0,0,2,-30,5,125\n1,2,0,20,0,150\n',
            'no_distance': '0,0,2,-30,5\n1,2,0,20,0\n',
            'no_source': '0,0,-30,5,125\n1,2,20,0,150\n',
            'plain': '0,0,-30,5\n1,2,20,0\n',
        }
        for layout, text in examples.items():
            with self.subTest(layout=layout):
                targets, others = frozen.eval_labels(io.BytesIO(('\ufeff' + text).encode()), layout)
                self.assertEqual(set(targets), {0})
                self.assertAlmostEqual(targets[0][1], -np.pi / 6)
                self.assertEqual(targets[0][0], 2 if layout in ('development', 'no_distance') else 0)
                self.assertEqual(others, {1})

    def test_invalid_azimuth_and_multiple_talkers(self):
        with self.assertRaisesRegex(ValueError, 'Invalid STARSS23 label'):
            frozen.eval_labels(io.BytesIO(b'0,0,181,0\n'), 'plain')
        targets, others = frozen.eval_labels(io.BytesIO(b'0,0,-30,0\n0,1,30,0\n1,0,45,0\n'), 'plain')
        self.assertEqual(set(targets), {1})
        self.assertEqual(others, set())
        targets, _ = frozen.eval_labels(io.BytesIO(b'0,0,30,0\n0,1,30,0\n'), 'plain')
        self.assertEqual(targets, {})

    def test_ambiguous_five_column_archive_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/'labels.zip'
            with ZipFile(path,'w') as z:
                z.writestr('mix001.csv','0,0,1,20,10\n')
            frozen.eval_layout.cache_clear()
            with patch.object(frozen,'_published',return_value=path):
                with self.assertRaisesRegex(ValueError,'ambiguous'):
                    frozen.eval_layout()
            frozen.eval_layout.cache_clear()

    def test_missing_or_duplicate_media_pairs_stop_the_index(self):
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)
            with ZipFile(folder/'mic_eval.zip','w') as z:
                z.writestr('mic/mix001.wav',b'a')
            with ZipFile(folder/'video_eval.zip','w') as z:
                z.writestr('video/mix002.mp4',b'v')
            with self.assertRaisesRegex(ValueError,'matching'):
                media.evaluation_index(folder,expected=1)

    def test_empty_protocol_manifest_is_not_a_freeze(self):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/'FROZEN-SHA256SUMS'
            path.touch()
            with patch.object(frozen,'FREEZE',path):
                with self.assertRaisesRegex(ValueError,'Incomplete'):
                    frozen.verify_freeze()


class MediaTests(unittest.TestCase):
    def test_perturbation_preserves_float_waveforms_and_decoded_video(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            (root/'AVQ').mkdir()
            t=np.arange(12000)/24000
            audio=np.stack([1.5*np.sin(2*np.pi*440*t+k*.1) for k in range(4)],axis=1).astype(np.float32)
            noise=np.random.default_rng(1).normal(0,.1,8000).astype(np.float32)
            def wav_bytes(value,rate):
                stream=io.BytesIO()
                sf.write(stream,value,rate,format='WAV',subtype='FLOAT')
                return stream.getvalue()
            with ZipFile(root/'mic.zip','w') as z:
                z.writestr('clip.wav',wav_bytes(audio,24000))
            with ZipFile(root/'AVQ/all_drone_noises.zip','w') as z:
                z.writestr('n120.wav',wav_bytes(noise,8000))
            image=np.random.default_rng(2).integers(0,256,(180,360,3),dtype=np.uint8)
            source=root/'source.mp4'
            subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-f','rawvideo',
                            '-pix_fmt','bgr24','-s','360x180','-r','30','-i','pipe:0','-an','-c:v',
                            'libx264rgb','-crf','0','-preset','fast',str(source)],input=image.tobytes()*6,
                           check=True,capture_output=True,timeout=30)
            opt={**frozen.features.DEFAULTS,'mix_to_noise_db':15.}
            paths,meta=media.render(root,root/'mic.zip','clip.wav',source,'clip',root/'rendered',opt)
            actual,rate=sf.read(paths['noise'],dtype='float32',always_2d=True)
            expected,_=media.noisy_audio(root,'clip',audio,24000,opt)
            np.testing.assert_array_equal(actual,expected)
            self.assertGreater(np.abs(actual).max(),1.)
            self.assertEqual(rate,24000)
            self.assertEqual(meta['waveform_sha256']['clean'],meta['waveform_sha256']['occlusion'])
            self.assertEqual(meta['waveform_sha256']['noise'],meta['waveform_sha256']['both'])
            self.assertEqual(meta['video_sha256']['clean'],meta['video_sha256']['noise'])
            cap=cv2.VideoCapture(str(root/'rendered/occlusion/video_360x180/clip.mp4'))
            ok,frame=cap.read()
            cap.release()
            self.assertTrue(ok)
            np.testing.assert_array_equal(frame,frozen.features._mask(image,meta['video']['mask_start'],.25))


class ServerSplitTests(unittest.TestCase):
    def test_development_predictions_use_only_models_trained_on_the_other_fold(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            records={'fold3_room1_mix001':{},'fold4_room2_mix001':{}}
            for rec in records:
                for condition in ('noise','occlusion','both'):
                    p=root/'media/development'/condition/'mic'/f'{rec}.wav'
                    p.parent.mkdir(parents=True,exist_ok=True)
                    p.touch()
            models={}
            for family in ('A','B'):
                model=root/f'models/{family}_s0/fixture/params_fixture_0020000.pth'
                model.parent.mkdir(parents=True)
                model.touch()
                models[family+'_s0']=model
            called=[]
            def fake_run(argv,cwd,log,seconds):
                listing=Path(argv[argv.index('-evalwt')+1])
                model=Path(argv[argv.index('-em')+1])
                names=[Path(line).stem for line in listing.read_text().splitlines()]
                called.append((model.parent.parent.name,names))
                out=model.parent/f'pred_{listing.stem}_0020000_speech'
                out.mkdir()
                for rec in names:
                    np.save(out/f'{rec}.npy',np.zeros((3,3,2,10)))
            cfg=dict(python_avseld='python',stage_timeout_seconds=60,job_timeout_seconds=60)
            with patch.object(server,'WORK',root), patch.object(server,'media_records',return_value=records), \
                 patch.object(server,'checkpoint',side_effect=models.__getitem__), patch.object(server,'command',side_effect=fake_run), \
                 patch.object(frozen,'SEEDS',(0,)):
                server.infer(cfg,'development')
                with self.assertRaisesRegex(ValueError,'saw development rooms'):
                    server.infer(cfg,'development',['C'])
            self.assertEqual(len(called),6)
            for tag,names in called:
                self.assertEqual(names,['fold4_room2_mix001'] if tag=='A_s0' else ['fold3_room1_mix001'])


if __name__ == '__main__':
    unittest.main()
