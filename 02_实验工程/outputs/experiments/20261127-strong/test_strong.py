"""Checks of the strong-model supplement against the upstream code it reimplements."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import strong


def upstream_args():
    return SimpleNamespace(feature_config=str(strong.UPSTREAM / "feature/feature.json"), sampling_frequency=strong.FS,
        train_wav_length=strong.WINDOW_S, stft_hop_size=strong.HOP, test_wav_hop_length=strong.STEP_S,
        fft_size=strong.FFT, feature="amp_phasediff", batch_size=4, target_embed_size=512,
        threshold_config=str(strong.UPSTREAM / "util/threshold_pit.json"))


class Upstream(unittest.TestCase):
    def test_window_starts_follow_the_upstream_detector(self):
        from seld_predictor import SELDDetector
        detector = SELDDetector(upstream_args(), clap_embedding=None)
        for duration in (2.4, 4.8, 7.19, 44.7, 60.0, 61.2, 328.4, 0.5):
            detector.set_duration(duration)
            np.testing.assert_array_equal(strong.starts(duration), detector.get_time_array())

    def test_label_frames_are_the_upstream_weighted_means(self):
        from seld_predictor import SELDDetector
        detector = SELDDetector(upstream_args(), clap_embedding=None)
        rng = np.random.default_rng(5)
        xyz = rng.normal(0, .6, (3, 3, 480))
        emb = rng.normal(0, 1, (3, 512, 480))
        classes = rng.normal(0, 1, (14, 512))
        found = strong.label_frames(xyz, emb, classes, 4.8)
        self.assertEqual(found["activity"].shape, (3, 48))
        for track in range(3):
            azi, ele, act = detector._xyz2azi_ele_bin(*(xyz[track, k].copy() for k in range(3)))
            for frame in (0, 7, 47):
                a, e, b, pooled = detector._azi_ele_bin_emb2mean(azi, ele, act, emb[track], frame * 10, frame * 10 + 10)
                np.testing.assert_allclose([found["azimuth"][track, frame], found["elevation"][track, frame],
                                            found["activity"][track, frame]], [a, e, b], rtol=1e-12)
                cosine = classes @ pooled / (np.linalg.norm(classes, axis=1) * np.linalg.norm(pooled))
                np.testing.assert_allclose(found["similarity"][track, :, frame], cosine, rtol=2e-5, atol=2e-6)

    def test_duration_cuts_trailing_frames(self):
        found = strong.label_frames(np.ones((3, 3, 480)), np.ones((3, 512, 480)), np.ones((14, 512)), 3.05)
        self.assertEqual(found["activity"].shape, (3, 30))

    def test_spectrogram_matches_the_upstream_file_reader(self):
        import soundfile as sf
        from wav_convertor import WavConvertor
        convertor = WavConvertor(upstream_args())
        wav = np.random.default_rng(2).normal(0, .1, (strong.FS * 3 + 77, 4)).astype("float32")
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "x.wav")
            sf.write(path, wav, strong.FS, subtype="FLOAT")
            padded, duration = convertor.wav_path2wav(path)
        spec, ours = strong.spectrogram(wav, convertor)
        self.assertEqual(duration, ours)
        np.testing.assert_array_equal(spec, convertor.wav2spec(padded))
        self.assertEqual(spec.shape[0], 7)

    def test_constants_are_the_upstream_defaults(self):
        self.assertEqual((strong.NET_RATE, strong.WINDOW, strong.STEP, strong.PER_LABEL), (100, 256, 240, 10))
        threshold = json.loads((strong.UPSTREAM / "util/threshold_pit.json").read_text())["threshold_bin"]
        self.assertEqual(threshold, strong.ACTIVITY_THRESHOLD)


class Readout(unittest.TestCase):
    def data(self):
        activity = np.array([[.9, .9, .2], [.5, .1, .8], [.1, .1, .1]])
        similarity = np.full((3, 14, 3), -1.0, dtype=np.float32)
        similarity[0, 5] = .4                            # track 0: a non-speech class everywhere
        similarity[1, 1] = .3                            # track 1: male speech everywhere
        similarity[2, 13] = .9                           # track 2: silent
        vector = np.zeros((3, 3, 3))
        for track, degrees in enumerate((10., 100., -100.)):
            vector[track, 0], vector[track, 1] = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
        return dict(activity=activity, similarity=similarity, vector=vector)

    def test_rules(self):
        frame = np.array([0, 1, 2, 5])
        data = self.data()
        got = lambda rule: np.rad2deg(strong.readout(data, frame, rule))            # noqa: E731
        np.testing.assert_allclose(got("speech_active")[:3], [100, 100, 100])
        np.testing.assert_allclose(got("max_activity")[:3], [10, 10, 100])
        np.testing.assert_allclose(got("speech_similarity")[:3], [100, 100, 100])
        for rule in strong.READOUTS:
            self.assertTrue(np.isnan(got(rule)[3]))                                # beyond the network output

    def test_no_speech_track_falls_back_to_the_most_active(self):
        data = self.data()
        data["similarity"][1, 1] = -1.0
        data["similarity"][1, 7] = .3
        np.testing.assert_allclose(np.rad2deg(strong.readout(data, np.arange(3), "speech_active")), [10, 10, 100])

    def test_direction_at_the_seam(self):
        """The Cartesian mean keeps a source at +-180 degrees there; the upstream angle mean would report 0."""
        angles = np.deg2rad(np.array([179., -179.] * 5))
        xyz = np.zeros((3, 3, 10))
        xyz[0, 0], xyz[0, 1] = np.cos(angles), np.sin(angles)
        found = strong.label_frames(xyz, np.ones((3, 512, 10)), np.ones((14, 512)), 0.1)
        self.assertAlmostEqual(abs(np.rad2deg(np.arctan2(found["vector"][0, 1, 0], found["vector"][0, 0, 0]))), 180, places=6)
        self.assertAlmostEqual(np.rad2deg(found["azimuth"][0, 0]), 0, places=6)


if __name__ == "__main__":
    unittest.main()
