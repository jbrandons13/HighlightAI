"""
pipeline/visual_analysis.py
Step 3A: Score video frames using SigLIP 2 vision-language model.
Handles both Option A (auto-detect) and Option B (user query).
"""
import torch
import numpy as np
from PIL import Image
from transformers import AutoModel, AutoProcessor


class VisualAnalyzer:
    DEFAULT_QUERIES = [
        "an exciting dramatic moment",
        "a funny humorous reaction",
        "an emotional touching scene",
        "a beautiful scenic view",
        "people cheering celebrating",
        "a surprising unexpected event",
        "an intense action scene",
        "an important key moment in a video",
    ]

    def __init__(self, model_name: str = "google/siglip2-base-patch16-224",
                 device: str = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        print(f"  Loading SigLIP 2 ({model_name}) on {device}...")
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()

        self._default_embeddings = self._encode_texts(self.DEFAULT_QUERIES)
        print(f"  SigLIP 2 ready. Pre-computed {len(self.DEFAULT_QUERIES)} default query embeddings.")

    def _extract_features(self, outputs):
        """Handle different output types from SigLIP 2."""
        if isinstance(outputs, torch.Tensor):
            features = outputs
        elif hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            features = outputs.pooler_output
        elif hasattr(outputs, 'last_hidden_state'):
            features = outputs.last_hidden_state[:, 0, :]
        else:
            raise TypeError(f"Unexpected output type: {type(outputs)}")
        return features / features.norm(dim=-1, keepdim=True)

    def _encode_image(self, frame_rgb: np.ndarray) -> torch.Tensor:
        image = Image.fromarray(frame_rgb)
        inputs = self.processor(images=[image], return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.get_image_features(**inputs)
        return self._extract_features(outputs)

    def _encode_texts(self, texts: list) -> torch.Tensor:
        inputs = self.processor(
            text=texts, return_tensors="pt",
            padding="max_length", max_length=64
        ).to(self.device)
        with torch.no_grad():
            outputs = self.model.get_text_features(**inputs)
        return self._extract_features(outputs)

    def score_default(self, frame_rgb: np.ndarray) -> float:
        img_emb = self._encode_image(frame_rgb)
        similarities = torch.cosine_similarity(img_emb, self._default_embeddings)
        return similarities.max().item()

    def score_with_query(self, frame_rgb: np.ndarray, user_query: str) -> float:
        img_emb = self._encode_image(frame_rgb)
        text_emb = self._encode_texts([user_query])
        similarity = torch.cosine_similarity(img_emb, text_emb)
        return similarity.item()

    def score_frame(self, frame_rgb: np.ndarray, user_query: str = None) -> dict:
        scores = {"visual_saliency": self.score_default(frame_rgb)}
        if user_query:
            scores["query_relevance"] = self.score_with_query(frame_rgb, user_query)
        return scores
