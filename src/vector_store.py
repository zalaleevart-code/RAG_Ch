# src/vector_store.py
import faiss
import numpy as np
import json
import pickle
from pathlib import Path
from typing import List, Dict, Tuple
from src.config import FAISS_INDEX_DIR


class VectorStore:
    def __init__(self, dimension: int):
        self.dimension = dimension
        self.index = None
        self.chunks = []

    def build_index(self, embeddings: np.ndarray, chunks: List[Dict]):
        """Построение FAISS индекса"""
        self.chunks = chunks
        self.index = faiss.IndexFlatL2(self.dimension)
        self.index.add(embeddings.astype(np.float32))
        print(f"✅ Индекс построен. Количество векторов: {self.index.ntotal}")

    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Dict]:
        """Поиск k ближайших чанков"""
        if self.index is None:
            raise ValueError("Индекс не построен. Сначала вызовите build_index()")

        distances, indices = self.index.search(query_embedding.astype(np.float32), k)

        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx < len(self.chunks):
                result = self.chunks[idx].copy()
                result["distance"] = float(dist)
                results.append(result)

        return results

    def save_index(self, path: Path = None):
        """Сохранение индекса и чанков"""
        if path is None:
            path = FAISS_INDEX_DIR

        path.mkdir(exist_ok=True)

        # Сохраняем FAISS индекс
        faiss.write_index(self.index, str(path / "index.faiss"))

        # Сохраняем чанки
        with open(path / "chunks.pkl", 'wb') as f:
            pickle.dump(self.chunks, f)

        print(f"✅ Индекс сохранен в {path}")

    def load_index(self, path: Path = None):
        """Загрузка индекса и чанков"""
        if path is None:
            path = FAISS_INDEX_DIR

        # Загружаем FAISS индекс
        self.index = faiss.read_index(str(path / "index.faiss"))
        self.dimension = self.index.d

        # Загружаем чанки
        with open(path / "chunks.pkl", 'rb') as f:
            self.chunks = pickle.load(f)

        print(f"✅ Индекс загружен. Количество векторов: {self.index.ntotal}")
        return self.chunks


# Тест
if __name__ == "__main__":
    # Создаем тестовые данные
    dimension = 384
    store = VectorStore(dimension)

    test_embeddings = np.random.rand(10, dimension)
    test_chunks = [{"id": f"ch_{i}", "text": f"Текст {i}"} for i in range(10)]

    store.build_index(test_embeddings, test_chunks)
    print(f"📊 В индексе {store.index.ntotal} векторов")

    # Тестовый поиск
    query_emb = np.random.rand(1, dimension)
    results = store.search(query_emb, k=3)
    print(f"🔍 Найдено {len(results)} результатов")