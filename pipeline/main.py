"""
main.py — AI Video Highlight Generator
Full pipeline: video → multimodal analysis → ranked highlights → clips

Usage:
    python main.py video.mp4
    python main.py video.mp4 --query "funny moments"
    python main.py video.mp4 --clips 3 --reframe smart
    python main.py video.mp4 --reframe off    # keep original aspect ratio
"""
import os
import time
import argparse

from pipeline.ingestion import extract_audio, get_video_metadata
from pipeline.segmentation import VideoSegmenter
from pipeline.visual_analysis import VisualAnalyzer
from pipeline.audio_analysis import AudioAnalyzer
from pipeline.speech_analysis import SpeechAnalyzer, LLMAnalyzer
from pipeline.emotion_analysis import FaceEmotionAnalyzer, AudioEmotionAnalyzer
from pipeline.scorer import HighlightScorer
from pipeline.assembler import extract_clip, create_highlight_reel


def run_pipeline(video_path: str, output_dir: str,
                 user_query: str = None, top_k: int = 5,
                 whisper_model: str = "base",
                 reframe_mode: str = "smart",
                 use_llm: bool = True,
                 use_emotion: bool = True) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    total_start = time.time()

    # =========================================================
    # STEP 1: INGESTION
    # =========================================================
    print("\n" + "=" * 60)
    print("STEP 1: Ingestion")
    print("=" * 60)
    audio_path = extract_audio(video_path, output_dir)
    metadata = get_video_metadata(video_path)
    fps = metadata["fps"]

    # =========================================================
    # STEP 2: SEGMENTATION
    # =========================================================
    print("\n" + "=" * 60)
    print("STEP 2: Shot Segmentation")
    print("=" * 60)
    segmenter = VideoSegmenter()
    scenes, _ = segmenter.detect_shots(video_path)
    segments = segmenter.merge_short_shots(scenes, fps, min_duration=3.0)
    keyframes = segmenter.extract_keyframes_from_video(video_path, segments, fps)

    # =========================================================
    # STEP 3A: VISUAL ANALYSIS
    # =========================================================
    print("\n" + "=" * 60)
    print("STEP 3A: Visual Analysis (SigLIP 2)")
    print("=" * 60)
    visual = VisualAnalyzer()

    # =========================================================
    # STEP 3B: AUDIO ANALYSIS
    # =========================================================
    print("\n" + "=" * 60)
    print("STEP 3B: Audio Analysis (librosa)")
    print("=" * 60)
    audio = AudioAnalyzer(audio_path)

    # =========================================================
    # STEP 3C: SPEECH & LLM ANALYSIS
    # =========================================================
    print("\n" + "=" * 60)
    print("STEP 3C: Speech & Language Analysis")
    print("=" * 60)
    speech = SpeechAnalyzer(model_size=whisper_model)
    transcript, language = speech.transcribe(audio_path)

    # LLM analysis (only if speech exists and API key is set)
    llm = None
    llm_scores = None
    if use_llm and speech.has_speech() and os.environ.get("GROQ_API_KEY"):
        try:
            llm = LLMAnalyzer()
            llm_input = []
            for i, (start_f, end_f) in enumerate(segments):
                start_sec = start_f / fps
                end_sec = end_f / fps
                text = speech.get_transcript_text(start_sec, end_sec)
                llm_input.append({
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "transcript": text,
                })
            llm_scores = llm.analyze_transcript(llm_input, user_query)
        except Exception as e:
            print(f"  LLM skipped: {e}")
            llm_scores = None
    elif not speech.has_speech():
        print("  No significant speech detected — skipping LLM analysis")
    elif not os.environ.get("GROQ_API_KEY"):
        print("  GROQ_API_KEY not set — skipping LLM analysis")

    # =========================================================
    # EMOTION MODELS (optional)
    # =========================================================
    face_emotion = None
    audio_emotion = None
    if use_emotion:
        print("\n" + "=" * 60)
        print("Loading emotion models...")
        print("=" * 60)
        try:
            face_emotion = FaceEmotionAnalyzer()
        except Exception as e:
            print(f"  Face emotion skipped: {e}")
        try:
            audio_emotion = AudioEmotionAnalyzer()
        except Exception as e:
            print(f"  Audio emotion skipped: {e}")

    # =========================================================
    # ANALYZE ALL SEGMENTS
    # =========================================================
    print("\n" + "=" * 60)
    print("Analyzing all segments...")
    print("=" * 60)

    segments_data = []
    for i, (start_f, end_f) in enumerate(segments):
        start_sec = start_f / fps
        end_sec = end_f / fps
        keyframe = keyframes.get((start_f, end_f))
        scores = {}

        # Visual (SigLIP 2)
        if keyframe is not None:
            visual_scores = visual.score_frame(keyframe, user_query)
            scores.update(visual_scores)
        else:
            scores["visual_saliency"] = 0.0
            if user_query:
                scores["query_relevance"] = 0.0

        # Audio (librosa)
        audio_scores = audio.score_segment(start_sec, end_sec)
        scores.update(audio_scores)

        # Speech presence
        scores["speech_score"] = speech.get_speech_score(start_sec, end_sec)

        # LLM score
        if llm_scores is not None:
            scores["llm_highlight_score"] = llm_scores[i]
        else:
            scores["llm_highlight_score"] = 0.0

        # Face emotion
        if face_emotion is not None and keyframe is not None:
            face_result = face_emotion.analyze_frame(keyframe)
            scores["face_emotion_score"] = face_result["face_emotion_score"]
        else:
            scores["face_emotion_score"] = 0.0

        # Audio emotion
        if audio_emotion is not None:
            audio_seg = audio.get_audio_array(start_sec, end_sec)
            audio_emo = audio_emotion.analyze_segment(audio_seg, sr=audio.sr)
            scores["audio_emotion_score"] = audio_emo["audio_emotion_score"]
        else:
            scores["audio_emotion_score"] = 0.0

        segments_data.append({
            "index": i,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "duration": end_sec - start_sec,
            "scores": scores,
            "transcript": speech.get_transcript_text(start_sec, end_sec),
        })

        if (i + 1) % 10 == 0 or i == len(segments) - 1:
            print(f"  Analyzed {i + 1}/{len(segments)} segments")

    # =========================================================
    # STEP 4: SCORING & RANKING
    # =========================================================
    print("\n" + "=" * 60)
    print("STEP 4: Scoring & Ranking")
    print("=" * 60)
    scorer = HighlightScorer()
    ranked = scorer.rank_segments(segments_data, has_query=(user_query is not None))

    if top_k > 0:
        selected = scorer.select_top_clips(ranked, top_k=top_k)
    else:
        selected = scorer.select_by_threshold(ranked, min_score=0.5, max_clips=10)

    print(f"\n  Top {len(selected)} highlights selected:")
    for i, seg in enumerate(selected):
        print(f"    [{i+1}] {seg['start_sec']:.1f}s — {seg['end_sec']:.1f}s | score: {seg['final_score']:.3f}")
        if seg.get("transcript"):
            print(f"         \"{seg['transcript'][:80]}...\"")
        if seg.get("llm_reason"):
            print(f"         LLM: {seg['llm_reason']}")

    # =========================================================
    # STEP 5: CLIP ASSEMBLY
    # =========================================================
    print("\n" + "=" * 60)
    print(f"STEP 5: Extracting Clips (reframe={reframe_mode})")
    print("=" * 60)
    clips_dir = os.path.join(output_dir, "clips")
    os.makedirs(clips_dir, exist_ok=True)

    clip_paths = []
    for i, seg in enumerate(selected):
        clip_path = os.path.join(clips_dir, f"highlight_{i+1}.mp4")
        extract_clip(video_path, seg["start_sec"], seg["end_sec"],
                     clip_path, reframe_mode=reframe_mode)
        clip_paths.append(clip_path)
        print(f"  Saved: {clip_path}")

    reel_path = os.path.join(output_dir, "highlight_reel.mp4")
    create_highlight_reel(clip_paths, reel_path)
    print(f"  Highlight reel: {reel_path}")

    # =========================================================
    elapsed = time.time() - total_start
    print("\n" + "=" * 60)
    print(f"COMPLETE in {elapsed:.1f}s")
    print(f"  {len(selected)} clips extracted")
    print(f"  Highlight reel: {reel_path}")
    print(f"  Reframe mode: {reframe_mode}")
    if user_query:
        print(f"  Query: \"{user_query}\"")
    print("=" * 60)

    return {
        "clips": clip_paths,
        "reel": reel_path,
        "selected": selected,
        "all_ranked": ranked,
        "metadata": metadata,
        "language": language,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Video Highlight Generator")
    parser.add_argument("video", help="Path to input video file")
    parser.add_argument("--query", "-q", help="What highlights to find (optional)")
    parser.add_argument("--clips", "-n", type=int, default=5, help="Number of clips (0=auto threshold)")
    parser.add_argument("--output", "-o", default="output/run", help="Output directory")
    parser.add_argument("--whisper", default="base", help="Whisper model (tiny/base/large-v3)")
    parser.add_argument("--reframe", default="smart", choices=["smart", "center", "off"],
                        help="9:16 reframe mode: smart (face-follow), center, or off")
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM analysis")
    parser.add_argument("--no-emotion", action="store_true", help="Disable emotion models")
    args = parser.parse_args()

    run_pipeline(
        video_path=args.video,
        output_dir=args.output,
        user_query=args.query,
        top_k=args.clips,
        whisper_model=args.whisper,
        reframe_mode=args.reframe,
        use_llm=not args.no_llm,
        use_emotion=not args.no_emotion,
    )
