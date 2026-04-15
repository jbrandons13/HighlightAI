"""
app.py — Gradio Web UI for AI Video Highlight Generator
Supports: file upload, YouTube URL, query conditioning, 9:16 reframing, LLM analysis

Run: python app.py
Open: http://localhost:7860
"""
import gradio as gr
import os
import shutil
import subprocess
from main import run_pipeline


def download_youtube(url: str) -> str:
    output_path = os.path.join("test_videos", "yt_download.mp4")
    os.makedirs("test_videos", exist_ok=True)
    if os.path.exists(output_path):
        os.remove(output_path)

    cmd = [
        "yt-dlp",
        "-f", "bestvideo[height<=720]+bestaudio",
        "--merge-output-format", "mp4",
        "-o", output_path,
        "--force-overwrites",
        "--no-playlist",
        "--max-filesize", "500M",
        url
    ]
    print(f"  Downloading YouTube video: {url}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Download failed: {result.stderr[:500]}")
    if not os.path.exists(output_path):
        raise RuntimeError("Download completed but file not found.")
    print(f"  Downloaded: {output_path}")
    return output_path


def process_video(video_file, youtube_url, user_query, selection_mode,
                  num_clips, reframe_mode, whisper_size, use_llm, use_emotion):
    # --- Determine video source ---
    video_path = None
    if youtube_url and youtube_url.strip():
        try:
            video_path = download_youtube(youtube_url.strip())
        except Exception as e:
            return None, [], f"YouTube download failed:\n{str(e)}"
    elif video_file is not None:
        video_path = video_file
    else:
        return None, [], "Please upload a video or paste a YouTube URL."

    # --- Clean previous output ---
    output_dir = "output/gradio_run"
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    # --- Settings ---
    query = user_query.strip() if user_query and user_query.strip() else None

    if selection_mode == "Auto (threshold-based)":
        k = 0
    else:
        k = int(num_clips)

    # Map reframe choice
    reframe_map = {
        "Smart (follow face, center fallback)": "smart",
        "Center crop": "center",
        "Off (keep original)": "off",
    }
    reframe = reframe_map.get(reframe_mode, "smart")

    # --- Run pipeline ---
    try:
        results = run_pipeline(
            video_path=video_path,
            output_dir=output_dir,
            user_query=query,
            top_k=k,
            whisper_model=whisper_size,
            reframe_mode=reframe,
            use_llm=use_llm,
            use_emotion=use_emotion,
        )
    except Exception as e:
        import traceback
        return None, [], f"Pipeline error:\n{traceback.format_exc()}"

    # --- Format results ---
    lines = []
    lines.append("=" * 50)
    lines.append("HIGHLIGHT DETECTION RESULTS")
    lines.append("=" * 50)
    lines.append("")

    mode = "Query-Conditioned (Option B)" if query else "Auto-Detect (Option A)"
    lines.append(f"Mode: {mode}")
    if query:
        lines.append(f"Query: \"{query}\"")
    lines.append(f"Language: {results['language']}")
    lines.append(f"Video duration: {results['metadata']['duration']:.1f}s")
    lines.append(f"Segments analyzed: {len(results['all_ranked'])}")
    lines.append(f"Clips selected: {len(results['selected'])}")
    lines.append(f"Reframe: {reframe_mode}")
    lines.append(f"LLM: {'enabled' if use_llm else 'disabled'}")
    lines.append(f"Emotion: {'enabled' if use_emotion else 'disabled'}")
    lines.append("")
    lines.append("-" * 50)
    lines.append("")

    for i, seg in enumerate(results["selected"]):
        duration = seg['end_sec'] - seg['start_sec']
        line = f"Clip {i+1}: {seg['start_sec']:.1f}s — {seg['end_sec']:.1f}s ({duration:.1f}s)"
        line += f" | Score: {seg['final_score']:.3f}"
        lines.append(line)

        if seg.get("llm_reason"):
            lines.append(f"  LLM: {seg['llm_reason']}")
        if seg.get("transcript"):
            preview = seg["transcript"][:120]
            if len(seg["transcript"]) > 120:
                preview += "..."
            lines.append(f"  Speech: \"{preview}\"")
        lines.append("")

    return results["reel"], results["clips"], "\n".join(lines)


# =========================================================
# Gradio Interface
# =========================================================
with gr.Blocks(title="AI Video Highlight Generator") as demo:

    gr.Markdown("""
    # 🎬 AI Video Highlight Generator
    
    Upload a video or paste a YouTube URL → get AI-generated highlight clips.
    
    **Option A (Auto):** Leave query empty — AI finds the most interesting moments using visual + audio + speech + emotion signals.
    
    **Option B (Conditioned):** Describe what you want — *"funny moments"*, *"exciting goals"*, *"emotional scenes"* — AI prioritizes matching content.
    """)

    with gr.Row():
        # --- Left Column: Inputs ---
        with gr.Column(scale=1):
            video_input = gr.Video(label="📁 Upload Video")

            youtube_input = gr.Textbox(
                label="🔗 Or paste YouTube URL",
                placeholder="https://www.youtube.com/watch?v=...",
            )
            gr.Markdown("*YouTube URL takes priority if both provided.*")

            query_input = gr.Textbox(
                label="🔍 What highlights do you want? (Optional)",
                placeholder="e.g., funny moments, exciting goals, beautiful scenery...",
            )

            with gr.Row():
                selection_mode = gr.Radio(
                    choices=["Auto (threshold-based)", "Fixed number"],
                    value="Auto (threshold-based)",
                    label="Selection mode"
                )
                num_clips = gr.Slider(
                    minimum=1, maximum=10, value=5, step=1,
                    label="Max clips (Fixed mode only)"
                )

            with gr.Row():
                reframe_mode = gr.Dropdown(
                    choices=[
                        "Smart (follow face, center fallback)",
                        "Center crop",
                        "Off (keep original)"
                    ],
                    value="Smart (follow face, center fallback)",
                    label="📱 9:16 Reframe"
                )
                whisper_size = gr.Dropdown(
                    choices=["tiny", "base", "large-v3"],
                    value="base",
                    label="Whisper model"
                )

            with gr.Row():
                use_llm = gr.Checkbox(
                    label="🧠 LLM Analysis (Groq — needs API key)",
                    value=True
                )
                use_emotion = gr.Checkbox(
                    label="😊 Emotion Detection (face + audio)",
                    value=True
                )

            run_btn = gr.Button(
                "🚀 Generate Highlights",
                variant="primary",
                size="lg"
            )

        # --- Right Column: Outputs ---
        with gr.Column(scale=1):
            reel_output = gr.Video(label="🎬 Highlight Reel")
            clips_output = gr.Files(label="📂 Individual Clips")
            results_text = gr.Textbox(
                label="📊 Analysis Results",
                lines=20
            )

    run_btn.click(
        fn=process_video,
        inputs=[video_input, youtube_input, query_input, selection_mode,
                num_clips, reframe_mode, whisper_size, use_llm, use_emotion],
        outputs=[reel_output, clips_output, results_text],
    )

    gr.Markdown("""
    ---
    **Pipeline:**
    1. **Segmentation** — TransNetV2 shot boundary detection
    2. **Visual** — SigLIP 2 visual interestingness + query matching
    3. **Audio** — librosa energy, onset density, brightness
    4. **Speech** — Faster-Whisper transcription + speech presence
    5. **LLM** — Groq (Llama 3.3 70B) semantic transcript analysis
    6. **Emotion** — DeepFace (face) + wav2vec2 (audio) emotion detection
    7. **Scoring** — Adaptive weighted combination → ranked highlights
    8. **Assembly** — FFmpeg clip extraction + smart 9:16 reframing
    
    *Master's Thesis — Multimodal AI Video Highlight Detection*
    """)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
