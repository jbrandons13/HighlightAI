"""
pipeline/assembler.py
Step 5: Extract clips, reframe to 9:16 with smart cropping, compile reel.

Smart reframe logic:
- Detect faces in the segment → if found, crop around the face (follow head)
- No face detected → center crop
"""
import subprocess
import os
import cv2
import numpy as np


def _detect_face_position(video_path: str, start_sec: float, end_sec: float) -> dict:
    """
    Sample a few frames from the segment and detect face position.
    Returns average face center X position relative to frame width (0.0-1.0).
    Returns None if no face found.
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if width == 0 or height == 0:
        cap.release()
        return {"has_face": False, "center_x": 0.5}

    # Load face detector (Haar cascade — fast, no GPU needed)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    # Sample 3 frames: start, middle, end of segment
    sample_times = [
        start_sec + (end_sec - start_sec) * ratio
        for ratio in [0.25, 0.5, 0.75]
    ]

    face_x_positions = []

    for t in sample_times:
        frame_num = int(t * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        if not ret:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(30, 30))

        for (x, y, w, h) in faces:
            center_x = (x + w / 2) / width
            face_x_positions.append(center_x)

    cap.release()

    if face_x_positions:
        avg_x = np.mean(face_x_positions)
        return {"has_face": True, "center_x": float(avg_x)}
    else:
        return {"has_face": False, "center_x": 0.5}


def _build_crop_filter(video_path: str, start_sec: float, end_sec: float,
                       reframe_mode: str) -> str:
    """
    Build FFmpeg crop filter string for 9:16 reframing.
    
    reframe_mode:
        "smart" — detect face, crop around it; fallback to center
        "center" — always center crop
        "off" — no cropping (keep original aspect ratio)
    """
    if reframe_mode == "off":
        return None

    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    # Target: 9:16 aspect ratio
    # crop_width = height * 9 / 16
    crop_w = int(height * 9 / 16)

    if crop_w >= width:
        # Video is already narrower than 9:16, just crop height
        crop_h = int(width * 16 / 9)
        y_offset = max(0, (height - crop_h) // 2)
        return f"crop={width}:{crop_h}:0:{y_offset}"

    if reframe_mode == "smart":
        face_info = _detect_face_position(video_path, start_sec, end_sec)
        center_x_ratio = face_info["center_x"]
    else:
        center_x_ratio = 0.5  # center crop

    # Calculate X offset based on face/center position
    x_center = int(center_x_ratio * width)
    x_offset = x_center - crop_w // 2

    # Clamp to valid range
    x_offset = max(0, min(x_offset, width - crop_w))

    return f"crop={crop_w}:{height}:{x_offset}:0"


def extract_clip(video_path: str, start_sec: float, end_sec: float,
                 output_path: str, reframe_mode: str = "smart") -> str:
    """
    Extract a single clip from the source video.
    
    reframe_mode: "smart" (face-follow), "center", or "off"
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    crop_filter = _build_crop_filter(video_path, start_sec, end_sec, reframe_mode)

    cmd = [
        "ffmpeg",
        "-ss", str(start_sec),
        "-i", video_path,
        "-to", str(end_sec - start_sec),
    ]

    if crop_filter:
        cmd += ["-vf", crop_filter]

    cmd += [
        "-c:v", "libx264",
        "-c:a", "aac",
        "-avoid_negative_ts", "1",
        "-y",
        output_path
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  Warning: FFmpeg clip issue: {result.stderr[:200]}")

    return output_path


def create_highlight_reel(clip_paths: list, output_path: str) -> str:
    """Concatenate multiple clips into a single highlight reel."""
    if not clip_paths:
        raise ValueError("No clips to concatenate")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # Need to re-encode to ensure same resolution/codec for concat
    # First pass: get dimensions of first clip
    probe_cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_streams", clip_paths[0]
    ]
    probe = subprocess.run(probe_cmd, capture_output=True, text=True)
    
    list_path = output_path + ".filelist.txt"
    with open(list_path, "w") as f:
        for path in clip_paths:
            abs_path = os.path.abspath(path)
            f.write(f"file '{abs_path}'\n")

    cmd = [
        "ffmpeg",
        "-f", "concat", "-safe", "0",
        "-i", list_path,
        "-c:v", "libx264", "-c:a", "aac",
        "-y", output_path
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if os.path.exists(list_path):
        os.remove(list_path)
    if result.returncode != 0:
        print(f"  Warning: FFmpeg concat issue: {result.stderr[:200]}")

    return output_path
