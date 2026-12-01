"""Horizontal SRP-PHAT for the four STARSS23 MIC channels, in release order."""

import numpy as np


def mic_positions():
    az = np.deg2rad([45, -45, 135, -135])
    el = np.deg2rad([35, -35, -35, 35])
    return 0.042 * np.stack([np.cos(el) * np.cos(az),
                             np.cos(el) * np.sin(az), np.sin(el)], axis=1)


class MicScan:
    def __init__(self, sample_rate, min_peak_margin=0.025):
        if sample_rate != 24000:
            raise ValueError(f"STARSS23 MIC requires 24000 Hz; received {sample_rate}")
        self.n_fft = 512
        self.upsample = 8
        self.min_peak_margin = min_peak_margin
        self.window = np.hanning(self.n_fft)
        self.i, self.j = np.triu_indices(4, k=1)
        self.az = np.deg2rad(np.arange(-180, 180, 4))
        az, el = np.meshgrid(self.az, np.deg2rad([-35, 0, 35]))
        look = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az),
                         np.sin(el)], axis=-1)
        positions = mic_positions()
        # Xi * conj(Xj) peaks at t_i - t_j. A capsule nearer the source is earlier.
        delay = -(positions[self.i] - positions[self.j]) @ look.reshape(-1, 3).T / 343
        self.delay_index = np.rint(delay * sample_rate * self.upsample).astype(int)
        hz = np.fft.rfftfreq(self.n_fft, 1 / sample_rate)
        self.band = (hz >= 300) & (hz <= 2500)

    def estimate(self, samples):
        if samples.ndim != 2 or samples.shape[1] != 4:
            raise ValueError("Expected samples x four MIC channels")
        if len(samples) < self.n_fft or np.mean(np.square(samples)) < 1e-7:
            return np.nan, 0.0
        frames = np.lib.stride_tricks.sliding_window_view(samples, self.n_fft, axis=0)
        frames = frames[::self.n_fft // 2] * self.window
        spectrum = np.fft.rfft(frames, axis=-1)
        cross = spectrum[:, self.i] * np.conj(spectrum[:, self.j])
        normalized = cross / np.maximum(np.abs(cross), 1e-12)
        gcc = np.fft.irfft(normalized.mean(axis=0) * self.band,
                           n=self.upsample * self.n_fft, axis=-1)
        power = gcc[np.arange(len(self.i))[:, None], self.delay_index].mean(axis=0)
        by_azimuth = power.reshape(-1, len(self.az)).max(axis=0)
        best = int(by_azimuth.argmax())
        far = np.cos(self.az - self.az[best]) < np.cos(np.deg2rad(30))
        peak = by_azimuth[best]
        quality = float((peak - by_azimuth[far].max()) / max(abs(peak), 1e-12))
        if peak <= 0 or quality < self.min_peak_margin:
            return np.nan, quality
        return float(self.az[best]), quality
