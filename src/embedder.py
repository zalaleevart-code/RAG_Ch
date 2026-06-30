# src/embedder.py
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict
from tqdm import tqdm
from src.config import EMBEDDING_MODEL


class Embedder:
    def __init__(self, model_name=EMBEDDING_MODEL):
        self.model_name = model_name
        self.model = None
        self._load_model()

    def _load_model(self):
        print(f"🔄 Загрузка модели {self.model_name}...")
        self.model = SentenceTransformer(self.model_name)
        print("✅ Модель загружена")

    def encode_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        if self.model is None:
            self._load_model()
        print(f"🔄 Векторизация {len(texts)} текстов...")
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        print(f"✅ Векторизация завершена. Размерность: {embeddings.shape}")
        return embeddings

    def encode_chunks(self, chunks: List[Dict]) -> np.ndarray:
        texts = [chunk["text"] for chunk in chunks]
        return self.encode_texts(texts)

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode_texts([query])

    def get_embedding_dimension(self) -> int:
        if self.model is None:
            self._load_model()
        return self.model.get_sentence_embedding_dimension()