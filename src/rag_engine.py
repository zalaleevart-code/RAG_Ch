# src/rag_engine.py
import ollama
from typing import List, Dict
from src.embedder import Embedder
from src.vector_store import VectorStore
from src.chunker import Chunker
from src.hybrid_search import HybridSearch  # ← НОВЫЙ ИМПОРТ
from src.config import LLM_MODEL, TOP_K


class RAGEngine:
    def __init__(self):
        self.embedder = Embedder()
        self.vector_store = None
        self.chunker = Chunker()
        self.hybrid_search = None  # ← НОВОЕ
        self.llm_model = LLM_MODEL

    def initialize_from_pdf(self, pdf_path=None):
        print("📄 Извлечение текста из PDF...")
        chunks = self.chunker.create_chunks(pdf_path)
        print("🔄 Векторизация чанков...")
        embeddings = self.embedder.encode_chunks(chunks)
        print("🏗️ Построение индекса...")
        dimension = self.embedder.get_embedding_dimension()
        self.vector_store = VectorStore(dimension)
        self.vector_store.build_index(embeddings, chunks)
        self.chunker.save_chunks(chunks)

        # ← НОВОЕ: инициализация гибридного поиска
        self.hybrid_search = HybridSearch(self.embedder, self.vector_store)
        print("✅ Гибридный поиск активирован")
        return chunks

    def retrieve(self, query: str, k: int = TOP_K) -> List[Dict]:
        """Гибридный поиск: семантический + ключевой"""
        if self.hybrid_search is None:
            # Fallback на обычный поиск
            query_embedding = self.embedder.encode_query(query)
            return self.vector_store.search(query_embedding, k=k)

        return self.hybrid_search.hybrid_search(query, k=k)

    def generate_response(self, query: str, context_chunks: List[Dict]) -> str:
        context = ""
        for i, chunk in enumerate(context_chunks, 1):
            context += f"\n--- Источник {i} (стр. {chunk['metadata']['page']}) ---\n"
            context += chunk['text'] + "\n"

        prompt = f"""
        Ты - эксперт по системе имитационного моделирования ALINA GPSS (GPSS Studio).

        ОТВЕЧАЙ ТОЛЬКО НА ОСНОВЕ ПРЕДОСТАВЛЕННОГО КОНТЕКСТА.
        Если информации нет в контексте, честно скажи: "В руководстве нет информации по этому вопросу."

        ИСПОЛЬЗУЙ СИНОНИМЫ ПРИ ПОИСКЕ:
        - Если вопрос про "как сделать" → ищи инструкции, руководства, пошаговые описания
        - Если вопрос про термины → ищи определения, понятия, объяснения
        - Если вопрос про функции → ищи описание возможностей, команд, блоков

        КОНТЕКСТ:
        {context}

        ВОПРОС ПОЛЬЗОВАТЕЛЯ:
        {query}

        ОТВЕТ (краткий, по делу, на русском языке):
        """

        try:
            response = ollama.chat(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}]
            )
            return response['message']['content']
        except Exception as e:
            return f"Ошибка при генерации ответа: {str(e)}"

    def answer(self, query: str, k: int = TOP_K) -> Dict:
        relevant_chunks = self.retrieve(query, k)
        answer = self.generate_response(query, relevant_chunks)
        return {
            "query": query,
            "answer": answer,
            "sources": [
                {
                    "text": chunk["text"][:200] + "...",
                    "page": chunk["metadata"]["page"],
                    "chapter": chunk["metadata"]["chapter"],
                    "section": chunk["metadata"]["section"],
                    "distance": chunk.get("distance", 0)
                }
                for chunk in relevant_chunks[:3]
            ]
        }