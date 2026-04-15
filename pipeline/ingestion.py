"""
pipeline/ingestion.py
Step 1: Extract audio from video and get metadata.
"""
import subprocess
import json
import os


def extract_audio(video_path: str, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    audio_path = os.path.join(output_dir, "audio.wav")

    cmd = [
        "ffmpeg", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        audio_path, "-y"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed: {result.stderr}")

    print(f"  Audio extracted: {audio_path}")
    return audio_path


def get_video_metadata(video_path: str) -> dict:
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_streams", "-show_format", video_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")

    data = json.loads(result.stdout)
    video_stream = None
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            video_stream = stream
            break

    if video_stream is None:
        raise RuntimeError("No video stream found")

    fps_str = video_stream.get("r_frame_rate", "30/1")
    num, den = map(int, fps_str.split("/"))
    fps = num / den

    metadata = {
        "duration": float(data["format"]["duration"]),
        "fps": fps,
        "width": int(video_stream["width"]),
        "height": int(video_stream["height"]),
    }
    print(f"  Duration: {metadata['duration']:.1f}s | FPS: {metadata['fps']:.1f} | Resolution: {metadata['width']}x{metadata['height']}")
    return metadata
