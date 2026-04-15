"""
pipeline/emotion_analysis.py
Face emotion detection (from video frames) and audio emotion detection.
Handles videos with no faces gracefully.
"""
import numpy as np
import warnings
warnings.filterwarnings("ignore")


class FaceEmotionAnalyzer:
    """Detect facial emotions in video keyframes using DeepFace."""

    INTENSE_EMOTIONS = ["happy", "surprise", "angry", "fear"]

    def __init__(self):
        from deepface import DeepFace
        self.deepface = DeepFace
        print("  FaceEmotionAnalyzer ready")

    def analyze_frame(self, frame_rgb: np.ndarray) -> dict:
        try:
            results = self.deepface.analyze(
                frame_rgb, actions=["emotion"],
                enforce_detection=False, silent=True
            )
            if isinstance(results, dict):
                results = [results]
            if not results:
                return self._no_face_result()

            best_score = 0.0
            best_emotion = None
            num_real_faces = 0

            for face in results:
                emotions = face.get("emotion", {})
                neutral_pct = emotions.get("neutral", 100)
                intense_sum = sum(emotions.get(e, 0) for e in self.INTENSE_EMOTIONS)

                if neutral_pct < 95:
                    num_real_faces += 1

                score = intense_sum / 100.0
                if score > best_score:
                    best_score = score
                    best_emotion = face.get("dominant_emotion", None)

            if num_real_faces == 0:
                return self._no_face_result()

            return {
                "face_detected": True,
                "face_emotion_score": min(best_score, 1.0),
                "dominant_emotion": best_emotion,
                "num_faces": num_real_faces,
            }
        except Exception:
            return self._no_face_result()

    @staticmethod
    def _no_face_result() -> dict:
        return {
            "face_detected": False,
            "face_emotion_score": 0.0,
            "dominant_emotion": None,
            "num_faces": 0,
        }


class AudioEmotionAnalyzer:
    """Detect emotions from audio using wav2vec2."""

    def __init__(self, device: str = "cuda"):
        from transformers import pipeline
        print("  Loading audio emotion model...")
        self.pipe = pipeline(
            "audio-classification",
            model="ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition",
            device=0 if device == "cuda" else -1
        )
        self.INTENSE_EMOTIONS = ["angry", "happy", "surprise", "fear"]
        print("  AudioEmotionAnalyzer ready")

    def analyze_segment(self, audio_array: np.ndarray, sr: int = 16000) -> dict:
        try:
            if len(audio_array) < sr * 0.5:
                return {"audio_emotion_score": 0.0, "dominant_emotion": None}

            max_samples = sr * 10
            if len(audio_array) > max_samples:
                mid = len(audio_array) // 2
                audio_array = audio_array[mid - max_samples // 2: mid + max_samples // 2]

            results = self.pipe(audio_array)
            intense_score = 0.0
            dominant = None
            dominant_score = 0.0

            for r in results:
                label = r["label"].lower()
                score = r["score"]
                if score > dominant_score:
                    dominant_score = score
                    dominant = label
                if label in self.INTENSE_EMOTIONS:
                    intense_score += score

            return {
                "audio_emotion_score": min(intense_score, 1.0),
                "dominant_emotion": dominant,
            }
        except Exception:
            return {"audio_emotion_score": 0.0, "dominant_emotion": None}
