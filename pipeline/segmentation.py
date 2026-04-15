"""
pipeline/segmentation.py
Step 2: Detect shot boundaries and split video into segments.
"""
import numpy as np
import cv2
from transnetv2_pytorch import TransNetV2


class VideoSegmenter:
    def __init__(self, device: str = "auto"):
        self.model = TransNetV2(device=device)
        print("  TransNetV2 model loaded")

    def detect_shots(self, video_path: str) -> tuple:
        video_frames, predictions, _ = self.model.predict_video(video_path)

        # Fix: convert tensor to numpy if needed
        if hasattr(predictions, 'cpu'):
            predictions = predictions.cpu().numpy()
        elif hasattr(predictions, 'numpy'):
            predictions = predictions.numpy()

        scenes = self.model.predictions_to_scenes(predictions)
        print(f"  Detected {len(scenes)} raw shots")
        return scenes, video_frames

    def merge_short_shots(self, scenes: np.ndarray, fps: float,
                          min_duration: float = 3.0) -> list:
        if len(scenes) == 0:
            return []

        merged = []
        current_start = int(scenes[0][0])
        current_end = int(scenes[0][1])

        for i in range(1, len(scenes)):
            duration = (current_end - current_start) / fps
            if duration < min_duration:
                current_end = int(scenes[i][1])
            else:
                merged.append((current_start, current_end))
                current_start = int(scenes[i][0])
                current_end = int(scenes[i][1])

        merged.append((current_start, current_end))
        print(f"  After merging short shots: {len(merged)} segments")
        return merged

    def extract_keyframes_from_video(self, video_path: str,
                                      segments: list, fps: float) -> dict:
        cap = cv2.VideoCapture(video_path)
        keyframes = {}

        for start_f, end_f in segments:
            mid_frame = (start_f + end_f) // 2
            cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame)
            ret, frame = cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                keyframes[(start_f, end_f)] = frame_rgb

        cap.release()
        print(f"  Extracted {len(keyframes)} keyframes")
        return keyframes
