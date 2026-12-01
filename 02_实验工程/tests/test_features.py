import tempfile
import unittest
import zipfile
from pathlib import Path
from shutil import which
from unittest.mock import patch

import cv2
import numpy as np
import soundfile as sf

from scripts.acoustics import MicScan
from scripts.features import (CONDITIONS, DEFAULTS, FEATURE_NAMES, MAX_CANDIDATES, _detect, _interference,
                             _make_detector, _mask, _new_vision, _plane_waves, extract_recording,
                             masked_bearing, panorama_bearing)


def _band_noise(n, rate, seed):
    freq = np.fft.rfftfreq(n, 1 / rate)
    spectrum = np.fft.rfft(np.random.default_rng(seed).normal(size=n)) * ((freq >= 400) & (freq <= 2200))
    return np.fft.irfft(spectrum, n=n)


class FeatureTests(unittest.TestCase):
    def test_mic_channel_order_and_arrival_sign(self):
        # STARSS23 release order gives positive y for channels 1 and 3.
        y = 0.042 * np.cos(np.deg2rad(35)) * np.sin(np.deg2rad(45)) * np.array([1, -1, 1, -1])
        n, rate = 4800, 24000
        freq = np.fft.rfftfreq(n, 1 / rate)
        rng = np.random.default_rng(31415)
        spectrum = np.fft.rfft(rng.normal(size=n)) * ((freq >= 400) & (freq <= 2200))
        scan = MicScan(rate)
        for sign in (-1, 1):
            delay = -sign * y / 343
            shifted = spectrum[None, :] * np.exp(-2j * np.pi * delay[:, None] * freq)
            wave = np.fft.irfft(shifted, n=n).T
            angle, margin = scan.estimate(wave)
            self.assertLessEqual(abs(np.rad2deg(angle) - sign * 90), 2.01)
            self.assertGreater(margin, scan.min_peak_margin)
        self.assertTrue(np.isnan(scan.estimate(np.zeros((n, 4)))[0]))

    def test_panorama_center_left_right_and_wrap(self):
        np.testing.assert_allclose(np.rad2deg(panorama_bearing(np.array([0, .25, .5, .75, 1]), 0)),
                                   [-180, 90, 0, -90, -180], atol=1e-7)

    def test_rendered_interference_has_a_direction_and_equal_capsule_power(self):
        n, rate = 4800, 24000
        scan = MicScan(rate)
        for azimuth in (-120, 30, 90):
            field = _plane_waves(_band_noise(n, rate, 7)[None], np.deg2rad([azimuth]), 0.0, rate)
            self.assertEqual(field.shape, (n, 4))
            self.assertLessEqual(abs(np.rad2deg(scan.estimate(field)[0]) - azimuth), 4.01)
        sources = np.stack([_band_noise(20 * n, rate, seed) for seed in range(4)])
        rotors = _plane_waves(sources, np.deg2rad(45 + 90 * np.arange(4)), np.deg2rad(30), rate)
        power = np.square(rotors).mean(axis=0)
        # Delays move energy in time only: every capsule keeps the summed source power,
        # up to the chance correlation between four finite, independent sources.
        np.testing.assert_allclose(power, np.square(sources).mean(axis=1).sum(), rtol=0.05)
        self.assertGreater(np.abs(rotors[:, 0] - rotors[:, 1]).max(), 1e-3)

    def test_masked_bearing_matches_the_painted_sector(self):
        width, opt = 384, {**DEFAULTS, "occlusion_fraction": 0.25}
        for start in (0.1, 0.5, 0.9):
            row = _mask(np.zeros((192, width, 3), dtype=np.uint8), start, 0.25)[96, :, 0]
            fraction = (np.arange(width) + 0.5) / width
            interior = np.abs(((fraction - start + 0.5) % 1 - 0.5)) > 2 / width
            interior &= np.abs(((fraction - start - 0.25 + 0.5) % 1 - 0.5)) > 2 / width
            flagged = masked_bearing(panorama_bearing(fraction, 0.0), np.float32(start), opt)
            np.testing.assert_array_equal(flagged[interior], row[interior] == 127)
            self.assertAlmostEqual(flagged.mean(), 0.25, delta=0.02)
        self.assertFalse(masked_bearing(np.array([np.nan, 0.3]), np.float32(np.nan), opt).any())
        self.assertFalse(masked_bearing(np.array([np.nan]), np.float32(0.4), opt).any())

    def test_detector_sees_the_padded_panorama_at_the_configured_scale(self):
        for scale, sizes in ((1.0, (480, 1280)), (0.5, (240, 640))):
            with patch("scripts.features.frozen_person_model") as build:
                _make_detector(Path("data/archives"), {**DEFAULTS, "detector": "torchvision",
                                                       "coco_input_scale": scale})
            self.assertEqual(build.call_args.args[1:], ("cpu", *sizes))

    def test_coco_ambiguity_and_causal_visual_association(self):
        settings = {**DEFAULTS, "detector": "torchvision"}
        prior = np.zeros((192, 384, 3), dtype=np.uint8)
        current = prior.copy()
        current[37:71, 235:260] = 255
        boxes = [(.9, (20, 30, 50, 120)), (.9, (220, 30, 60, 120))]
        data = _new_vision(3)
        with patch("scripts.features.coco_candidates", return_value=boxes):
            _detect(None, current, 0, data, settings, None)
            _detect(None, prior, 1, data, settings, prior)
            _detect(None, current, 2, data, settings, prior)
        self.assertTrue(np.isnan(data["geom"][:2]).all())
        self.assertTrue((data["x"][:2] == 0).all())
        self.assertEqual(data["box_count"].tolist(), [2, 2, 2])
        self.assertAlmostEqual(data["geom"][2], panorama_bearing(250 / 384, 0), places=5)
        # Every proposal is kept, including on frames whose association was ambiguous.
        self.assertEqual(data["cand_geom"].shape, (3, MAX_CANDIDATES))
        self.assertTrue(np.isfinite(data["cand_geom"][:, :2]).all())
        self.assertTrue(np.isnan(data["cand_geom"][:, 2:]).all())
        self.assertEqual({round(float(v), 4) for v in data["cand_geom"][0, :2]},
                         {round(float(panorama_bearing(x / 384, 0)), 4) for x in (45, 250)})
        np.testing.assert_array_equal(data["cand_x"][2, 0], data["x"][2])
        self.assertEqual(data["cand_geom"][2, 0], data["geom"][2])
        gap = FEATURE_NAMES.index("association_gap_tanh")
        self.assertGreater(data["cand_x"][2, 0, gap], 0)
        self.assertLess(data["cand_x"][2, 1, gap], 0)
        self.assertGreater(data["cand_association"][2, 0], data["cand_association"][2, 1])

    @unittest.skipUnless(which("ffprobe"), "ffprobe is required for presentation timestamps")
    def test_paired_conditions_use_same_untouched_observations(self):
        rate = 24000
        rng = np.random.default_rng(817)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for directory in ("STARSS23", "AVQ"):
                (root / directory).mkdir()
            source = rng.normal(scale=0.05, size=rate * 2 + 12)
            wav = np.stack([source[d:d + rate * 2] for d in (6, 0, 6, 0)], axis=1)
            sf.write(root / "scene.wav", wav, rate)
            sf.write(root / "n120.wav", rng.normal(scale=.08, size=7000), 8000)
            vidpath = root / "scene.mp4"
            writer = cv2.VideoWriter(str(vidpath), cv2.VideoWriter_fourcc(*"mp4v"), 15, (320, 160))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(30):
                    writer.write(np.full((160, 320, 3), 48, dtype=np.uint8))
            finally:
                writer.release()
            for archive, filename in (("STARSS23/mic_dev.zip", "scene.wav"),
                                      ("STARSS23/video_dev.zip", "scene.mp4"),
                                      ("AVQ/all_drone_noises.zip", "n120.wav")):
                with zipfile.ZipFile(root / archive, "w") as z:
                    z.write(root / filename, "nested/" + filename)
            rec = {"recording": "fixture", "audio_member": "nested/scene.wav",
                   "video_member": "nested/scene.mp4"}
            result = extract_recording(root, rec, step_frames=3, max_seconds=1.21,
                                       conditions=list(CONDITIONS), settings={"visual_width": 384})
            for obs in result.values():
                np.testing.assert_array_equal(obs["frame"], [0, 3, 6, 9, 12])
                self.assertEqual(obs["x"].shape, (5, len(FEATURE_NAMES)))
                self.assertEqual(obs["cand_x"].shape, (5, MAX_CANDIDATES, len(FEATURE_NAMES)))
                self.assertTrue(np.isnan(obs["geom"]).all())
                self.assertTrue((obs["x"] == 0).all())
                # The frame shown by the end of each 100 ms label bin, never a later one.
                bin_end = (obs["frame"] + 1) / 10
                self.assertTrue((obs["video_pts"] <= bin_end + 1e-7).all())
                self.assertTrue((obs["video_pts"] > bin_end - 1 / 15 - 1e-6).all())
                self.assertTrue(np.isnan(obs["audio"][0]))
            for a, b, keys in (("clean", "noise", ("x", "geom", "cand_geom")), ("clean", "occlusion", ("audio",)),
                               ("noise", "both", ("audio", "noise_gain", "noise_offset_sample", "noise_yaw_deg")),
                               ("occlusion", "both", ("x", "geom", "mask_start_fraction"))):
                for key in keys:
                    np.testing.assert_equal(result[a][key], result[b][key])
            self.assertGreater(result["noise"]["noise_gain"][0], 0)
            self.assertTrue(0 <= result["noise"]["noise_yaw_deg"][0] < 360)
            self.assertTrue(np.isnan(result["clean"]["noise_yaw_deg"]).all())
            self.assertLess(result["both"]["mask_start_fraction"][0], 1)

            # The previous anchor observes each bin from its start: one bin earlier in both modalities.
            legacy = extract_recording(root, rec, step_frames=3, max_seconds=1.21, conditions=["clean"],
                                       settings={"visual_width": 384, "observation_anchor": "bin_start"})["clean"]
            self.assertTrue((legacy["video_pts"] <= legacy["frame"] / 10 + 1e-7).all())
            self.assertTrue((legacy["video_pts"] < result["clean"]["video_pts"]).all())

            audio = wav.astype(np.float32)
            target = np.square(audio).mean() * 10 ** (-DEFAULTS["mix_to_noise_db"] / 10)
            rotors, offset, gain, yaw = _interference(root, "fixture", audio, rate, DEFAULTS)
            copied, same_offset, _, no_yaw = _interference(root, "fixture", audio, rate,
                                                           {**DEFAULTS, "noise_layout": "identical"})
            self.assertEqual((rotors.shape, copied.shape), ((len(audio), 4), (len(audio), 1)))
            self.assertEqual(offset, same_offset)
            self.assertTrue(np.isnan(no_yaw) and 0 <= yaw < 360 and gain > 0)
            for field in (rotors, copied):
                self.assertAlmostEqual(np.square(field).mean() / target, 1.0, places=3)
            with self.assertRaises(ValueError):
                extract_recording(root, rec, step_frames=3, max_seconds=1.21, conditions=["clean"],
                                  settings={"observation_anchor": "centre"})


if __name__ == "__main__":
    unittest.main()
