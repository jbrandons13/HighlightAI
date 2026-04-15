# 🎬 AI Video Highlight Generator

Multimodal AI system that automatically detects and extracts highlights from long videos. Produces short-form vertical (9:16) clips ready for YouTube Shorts, TikTok, and Instagram Reels.

## Features

- **Option A (Auto-detect):** Finds the most interesting moments using visual, audio, speech, and emotion signals
- **Option B (Query-conditioned):** User describes what highlights they want in natural language
- **Multimodal analysis:** Works on all video types — sports, podcasts, travel vlogs, music, gaming
- **Smart 9:16 reframing:** Follows faces when detected, center-crops otherwise
- **LLM-enhanced scoring:** Groq (Llama 3.3 70B) analyzes transcript semantics
- **Adaptive weights:** Auto-adjusts when video has no faces or no speech
- **YouTube URL support:** Paste a link, auto-download and process

## Pipeline

```
Video → TransNetV2 (segmentation) → SigLIP 2 (visual) + librosa (audio)
      + Whisper (speech) + Groq LLM (semantic) + DeepFace (face emotion)
      + wav2vec2 (audio emotion) → Adaptive scoring → FFmpeg (clip assembly)
```

## Quick Start

```bash
# 1. Setup
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Set Groq API key (free at console.groq.com)
export GROQ_API_KEY=gsk_your_key_here

# 3. Verify
python test_setup.py

# 4. Run CLI
python main.py video.mp4
python main.py video.mp4 --query "funny moments" --reframe smart

# 5. Run Web UI
python app.py
# Open http://localhost:7860
```

## CLI Options

```
python main.py video.mp4 [options]

--query, -q      What highlights to find (optional, enables Option B)
--clips, -n      Number of clips (default: 5, use 0 for auto-threshold)
--output, -o     Output directory (default: output/run)
--whisper        Whisper model: tiny, base, large-v3 (default: base)
--reframe        9:16 mode: smart, center, off (default: smart)
--no-llm         Disable LLM analysis
--no-emotion     Disable emotion models
```

## Models Used

| Model | Purpose |
|-------|---------|
| TransNetV2 | Shot boundary detection |
| SigLIP 2 (Google) | Visual scoring + query matching |
| librosa | Audio energy, onset density |
| Faster-Whisper | Speech transcription |
| Groq Llama 3.3 70B | Semantic transcript analysis |
| DeepFace | Facial emotion detection |
| wav2vec2 | Audio emotion detection |

## Master's Thesis Project
Multimodal AI Video Highlight Detection with Query-Conditioned Scoring
