"""
pipeline/speech_analysis.py
Step 3C: Speech transcription (Whisper) + LLM semantic analysis (Groq).
Combined into one module since LLM depends on transcript.
"""
import os
import json
from faster_whisper import WhisperModel


class SpeechAnalyzer:
    """Transcribe audio and score segments by speech presence."""

    def __init__(self, model_size: str = "base", device: str = "cuda"):
        print(f"  Loading Whisper ({model_size}) on {device}...")
        self.model = WhisperModel(model_size, device=device, compute_type="float16")
        print("  Whisper ready")
        self._transcript = None
        self._language = None

    def transcribe(self, audio_path: str) -> tuple:
        print("  Transcribing audio (this may take a while)...")
        segments_gen, info = self.model.transcribe(
            audio_path, word_timestamps=True, vad_filter=True
        )
        self._transcript = []
        for seg in segments_gen:
            self._transcript.append({
                "start": seg.start,
                "end": seg.end,
                "text": seg.text.strip(),
            })
        self._language = info.language
        total_text = " ".join(s["text"] for s in self._transcript)
        print(f"  Transcription done: {len(self._transcript)} segments, language={self._language}")
        print(f"  Preview: {total_text[:200]}...")
        return self._transcript, self._language

    def get_speech_score(self, start_sec: float, end_sec: float) -> float:
        if self._transcript is None:
            raise RuntimeError("Call transcribe() first!")
        total_duration = end_sec - start_sec
        if total_duration <= 0:
            return 0.0
        speech_duration = 0.0
        for seg in self._transcript:
            overlap_start = max(seg["start"], start_sec)
            overlap_end = min(seg["end"], end_sec)
            if overlap_end > overlap_start:
                speech_duration += (overlap_end - overlap_start)
        return min(speech_duration / total_duration, 1.0)

    def get_transcript_text(self, start_sec: float, end_sec: float) -> str:
        if self._transcript is None:
            return ""
        texts = []
        for seg in self._transcript:
            if seg["end"] > start_sec and seg["start"] < end_sec:
                texts.append(seg["text"])
        return " ".join(texts)

    def has_speech(self) -> bool:
        """Check if the video has any meaningful speech."""
        if self._transcript is None:
            return False
        total_text = " ".join(s["text"] for s in self._transcript).strip()
        return len(total_text) > 50  # more than 50 chars = has speech


class LLMAnalyzer:
    """Use LLM (via Groq) to semantically analyze transcript for highlights."""

    def __init__(self, model: str = "llama-3.3-70b-versatile"):
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY not set. Get free key at console.groq.com\n"
                "Then: export GROQ_API_KEY=gsk_your_key_here"
            )
        from groq import Groq
        self.client = Groq(api_key=api_key)
        self.model = model
        print(f"  LLM Analyzer ready (Groq: {model})")

    def analyze_transcript(self, segments: list, user_query: str = None) -> list:
        """
        Send transcript segments to LLM for highlight scoring.
        Returns list of float scores (0.0-1.0), one per segment.
        """
        transcript_lines = []
        valid_indices = []

        for i, seg in enumerate(segments):
            text = seg.get("transcript", "").strip()
            if text:
                start = seg["start_sec"]
                end = seg["end_sec"]
                transcript_lines.append(
                    f"[Segment {i}] ({start:.1f}s - {end:.1f}s): \"{text}\""
                )
                valid_indices.append(i)

        if not transcript_lines:
            print("  LLM: No speech found, skipping")
            return [0.0] * len(segments)

        transcript_block = "\n".join(transcript_lines)

        query_instruction = ""
        if user_query:
            query_instruction = (
                f"\nThe user specifically wants highlights about: \"{user_query}\"\n"
                f"Prioritize segments that match this request.\n"
            )

        prompt = f"""You are a video highlight detection AI. Below is the transcript of a video, split into segments with timestamps.

Rate each segment from 0 to 10 for "highlight worthiness."

Consider:
- Is this a key moment, climax, or turning point?
- Is this emotionally impactful (funny, exciting, touching, surprising)?
- Would this work as a standalone short clip?
- Is this a memorable quote or soundbite?
- Is this filler, transition, or repetitive content? (score low)
{query_instruction}
TRANSCRIPT:
{transcript_block}

IMPORTANT: Respond with ONLY a valid JSON object in this exact format, nothing else:
{{"scores": [{{"segment": 0, "score": 7, "reason": "brief reason"}}, ...]}}

Only include segments that have transcript text. Score 0-10 where:
0-2 = filler/transition, 3-4 = normal, 5-6 = interesting, 7-8 = highlight, 9-10 = must-see"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a precise video analysis AI. Always respond with valid JSON only."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=4096,
            )

            result_text = response.choices[0].message.content.strip()
            if result_text.startswith("```"):
                result_text = result_text.split("\n", 1)[1]
                result_text = result_text.rsplit("```", 1)[0]

            result = json.loads(result_text)
            scores = [0.0] * len(segments)
            llm_scores = result.get("scores", [])

            for item in llm_scores:
                idx = item.get("segment", -1)
                score = item.get("score", 0)
                reason = item.get("reason", "")
                if 0 <= idx < len(segments):
                    scores[idx] = score / 10.0
                    segments[idx]["llm_reason"] = reason

            scored_count = sum(1 for s in scores if s > 0)
            print(f"  LLM scored {scored_count}/{len(valid_indices)} speech segments")

            top = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:3]
            for idx, score in top:
                if score > 0:
                    reason = segments[idx].get("llm_reason", "")
                    print(f"    Top: Segment {idx} (score={score:.1f}) — {reason}")

            return scores

        except json.JSONDecodeError as e:
            print(f"  LLM: Failed to parse JSON: {e}")
            return [0.0] * len(segments)
        except Exception as e:
            print(f"  LLM: API error: {e}")
            return [0.0] * len(segments)
