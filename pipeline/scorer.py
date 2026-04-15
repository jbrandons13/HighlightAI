"""
pipeline/scorer.py
Step 4: Combine all analysis scores into a final highlight ranking.
Supports adaptive weights based on video content.
"""
import numpy as np


class HighlightScorer:

    WEIGHTS_DEFAULT = {
        "visual_saliency":     0.25,
        "audio_energy":        0.18,
        "audio_onset":         0.05,
        "audio_brightness":    0.02,
        "speech_score":        0.10,
        "face_emotion_score":  0.10,
        "audio_emotion_score": 0.05,
        "llm_highlight_score": 0.25,
    }

    WEIGHTS_QUERY = {
        "query_relevance":     0.30,
        "visual_saliency":     0.10,
        "audio_energy":        0.12,
        "audio_onset":         0.03,
        "audio_brightness":    0.02,
        "speech_score":        0.05,
        "face_emotion_score":  0.08,
        "audio_emotion_score": 0.05,
        "llm_highlight_score": 0.25,
    }

    @staticmethod
    def normalize(values: list) -> list:
        arr = np.array(values, dtype=float)
        v_min, v_max = arr.min(), arr.max()
        if v_max == v_min:
            return [0.5] * len(values)
        return ((arr - v_min) / (v_max - v_min)).tolist()

    def adapt_weights(self, segments: list, has_query: bool = False) -> dict:
        weights = dict(self.WEIGHTS_QUERY if has_query else self.WEIGHTS_DEFAULT)

        # If no faces in most segments → redistribute face weight
        face_count = sum(1 for s in segments if s["scores"].get("face_emotion_score", 0) > 0)
        face_ratio = face_count / len(segments) if segments else 0
        if face_ratio < 0.2:
            redistribute = weights.get("face_emotion_score", 0)
            weights["face_emotion_score"] = 0.0
            weights["visual_saliency"] += redistribute * 0.5
            weights["audio_energy"] += redistribute * 0.5

        # If no LLM scores (no speech or API failed) → redistribute LLM weight
        llm_count = sum(1 for s in segments if s["scores"].get("llm_highlight_score", 0) > 0)
        llm_ratio = llm_count / len(segments) if segments else 0
        if llm_ratio < 0.1:
            redistribute = weights.get("llm_highlight_score", 0)
            weights["llm_highlight_score"] = 0.0
            weights["visual_saliency"] += redistribute * 0.4
            weights["audio_energy"] += redistribute * 0.3
            weights["speech_score"] += redistribute * 0.3

        return weights

    def rank_segments(self, segments: list, has_query: bool = False) -> list:
        if not segments:
            return []

        weights = self.adapt_weights(segments, has_query)

        # Collect all score keys
        all_keys = set()
        for seg in segments:
            all_keys.update(seg["scores"].keys())

        # Normalize each score type
        for key in all_keys:
            raw_values = [seg["scores"].get(key, 0.0) for seg in segments]
            normed = self.normalize(raw_values)
            for i, seg in enumerate(segments):
                seg.setdefault("scores_norm", {})[key] = normed[i]

        # Weighted final score
        for seg in segments:
            final = 0.0
            for key, weight in weights.items():
                if key in seg["scores_norm"]:
                    final += weight * seg["scores_norm"][key]
            seg["final_score"] = final

        segments.sort(key=lambda x: x["final_score"], reverse=True)
        return segments

    def select_top_clips(self, ranked_segments: list, top_k: int = 5,
                         min_gap_sec: float = 5.0, min_duration_sec: float = 2.0) -> list:
        selected = []
        for seg in ranked_segments:
            if seg.get("duration", float('inf')) < min_duration_sec:
                continue
            too_close = False
            for prev in selected:
                if abs(seg["start_sec"] - prev["start_sec"]) < min_gap_sec:
                    too_close = True
                    break
            if not too_close:
                selected.append(seg)
            if len(selected) >= top_k:
                break
        selected.sort(key=lambda x: x["start_sec"])
        return selected

    def select_by_threshold(self, ranked_segments: list, min_score: float = 0.5,
                            max_clips: int = 10, min_gap_sec: float = 5.0,
                            min_duration_sec: float = 2.0) -> list:
        selected = []
        for seg in ranked_segments:
            if seg["final_score"] < min_score:
                break
            if seg.get("duration", float('inf')) < min_duration_sec:
                continue
            too_close = False
            for prev in selected:
                if abs(seg["start_sec"] - prev["start_sec"]) < min_gap_sec:
                    too_close = True
                    break
            if not too_close:
                selected.append(seg)
            if len(selected) >= max_clips:
                break
        selected.sort(key=lambda x: x["start_sec"])
        return selected
