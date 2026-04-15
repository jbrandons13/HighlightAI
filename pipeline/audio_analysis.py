"""
pipeline/audio_analysis.py
Step 3B: Analyze audio for energy levels and dynamic changes.
"""
import numpy as np
import librosa


class AudioAnalyzer:
    def __init__(self, audio_path: str, sr: int = 16000):
        print(f"  Loading audio: {audio_path}")
        self.y, self.sr = librosa.load(audio_path, sr=sr)
        self.duration = len(self.y) / self.sr
        print(f"  Audio loaded: {self.duration:.1f}s")

    def _get_segment(self, start_sec: float, end_sec: float) -> np.ndarray:
        start_sample = max(0, int(start_sec * self.sr))
        end_sample = min(len(self.y), int(end_sec * self.sr))
        return self.y[start_sample:end_sample]

    def get_energy_score(self, start_sec: float, end_sec: float) -> float:
        segment = self._get_segment(start_sec, end_sec)
        if len(segment) == 0:
            return 0.0
        return float(np.sqrt(np.mean(segment ** 2)))

    def get_onset_density(self, start_sec: float, end_sec: float) -> float:
        segment = self._get_segment(start_sec, end_sec)
        duration = end_sec - start_sec
        if len(segment) < self.sr * 0.5 or duration <= 0:
            return 0.0
        onsets = librosa.onset.onset_detect(y=segment, sr=self.sr)
        return float(len(onsets) / duration)

    def get_spectral_centroid(self, start_sec: float, end_sec: float) -> float:
        segment = self._get_segment(start_sec, end_sec)
        if len(segment) < self.sr * 0.1:
            return 0.0
        centroid = librosa.feature.spectral_centroid(y=segment, sr=self.sr)
        return float(np.mean(centroid))

    def score_segment(self, start_sec: float, end_sec: float) -> dict:
        return {
            "audio_energy": self.get_energy_score(start_sec, end_sec),
            "audio_onset": self.get_onset_density(start_sec, end_sec),
            "audio_brightness": self.get_spectral_centroid(start_sec, end_sec),
        }

    def get_audio_array(self, start_sec: float, end_sec: float) -> np.ndarray:
        """Return raw audio array for a segment (used by audio emotion)."""
        return self._get_segment(start_sec, end_sec)
