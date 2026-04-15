"""
test_setup.py — Verify all dependencies are installed and working.
"""
import sys

print("=" * 50)
print("DEPENDENCY CHECK")
print("=" * 50)

# PyTorch + CUDA
try:
    import torch
    gpu_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if gpu_ok else "NO GPU"
    print(f"[{'OK' if gpu_ok else 'WARN'}] PyTorch {torch.__version__} | GPU: {gpu_name}")
except Exception as e:
    print(f"[FAIL] PyTorch: {e}")

# TransNetV2
try:
    from transnetv2_pytorch import TransNetV2
    print("[OK] TransNetV2")
except Exception as e:
    print(f"[FAIL] TransNetV2: {e}")

# Faster-Whisper
try:
    from faster_whisper import WhisperModel
    print("[OK] Faster-Whisper")
except Exception as e:
    print(f"[FAIL] Faster-Whisper: {e}")

# SigLIP 2
try:
    from transformers import AutoModel, AutoProcessor
    print("[OK] Transformers (SigLIP 2)")
except Exception as e:
    print(f"[FAIL] Transformers: {e}")

# librosa
try:
    import librosa
    print(f"[OK] librosa {librosa.__version__}")
except Exception as e:
    print(f"[FAIL] librosa: {e}")

# OpenCV
try:
    import cv2
    print(f"[OK] OpenCV {cv2.__version__}")
except Exception as e:
    print(f"[FAIL] OpenCV: {e}")

# FFmpeg
try:
    import subprocess
    result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
    if result.returncode == 0:
        print(f"[OK] FFmpeg")
    else:
        print("[FAIL] FFmpeg not found")
except Exception as e:
    print(f"[FAIL] FFmpeg: {e}")

# Gradio
try:
    import gradio as gr
    print(f"[OK] Gradio {gr.__version__}")
except Exception as e:
    print(f"[FAIL] Gradio: {e}")

# Groq
try:
    import groq
    key = "SET" if __import__('os').environ.get("GROQ_API_KEY") else "NOT SET"
    print(f"[OK] Groq SDK | API key: {key}")
except Exception as e:
    print(f"[WARN] Groq: {e} (LLM features will be disabled)")

# DeepFace
try:
    from deepface import DeepFace
    print("[OK] DeepFace")
except Exception as e:
    print(f"[WARN] DeepFace: {e} (face emotion will be disabled)")

# yt-dlp
try:
    result = subprocess.run(["yt-dlp", "--version"], capture_output=True, text=True)
    if result.returncode == 0:
        print(f"[OK] yt-dlp {result.stdout.strip()}")
    else:
        print("[WARN] yt-dlp not found (YouTube downloads disabled)")
except Exception as e:
    print(f"[WARN] yt-dlp: {e}")

print("\n" + "=" * 50)
print("Fix any [FAIL] items. [WARN] items are optional.")
print("=" * 50)
