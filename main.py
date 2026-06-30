# main.py
import sys
import ollama
from pathlib import Path
from src.rag_engine import RAGEngine
from src.vector_store import VectorStore
from src.hybrid_search import HybridSearch
from src.config import PDF_PATH, LLM_MODEL, FAISS_INDEX_DIR, OUTPUT_DIR


def check_ollama():
    try:
        ollama.list()
        print("Ollama работает.")
        return True
    except Exception as e:
        print(f"Ollama НЕ ДОСТУПЕН: {e}")
        return False


def main():
    print("=" * 60)
    print("ИИ-консультант по ALINA GPSS (GPSS Studio)")
    print("=" * 60)

    if not check_ollama():
        return

    if not PDF_PATH.exists():
        print(f"PDF не найден: {PDF_PATH}")
        return

    rag = RAGEngine()
    rag.embedder = rag.embedder  # уже создан в __init__

    index_path = FAISS_INDEX_DIR / "index.faiss"
    chunks_path = OUTPUT_DIR / "chunks.json"

    if index_path.exists() and chunks_path.exists():
        print("Загрузка сохраненного индекса...")
        rag.vector_store = VectorStore(dimension=0)
        rag.vector_store.load_index()
        rag.hybrid_search = HybridSearch(rag.embedder, rag.vector_store)
        rag._initialized = True
        print("Система загружена из кеша!")
    else:
        print("Индекс не найден, создаем новый...")
        rag.initialize_from_pdf()

    print("\nСистема готова к работе!")
    print(f"Модель: {LLM_MODEL}")
    print("Введите 'exit' для выхода\n")

    while True:
        try:
            query = input("\nВаш вопрос: ").strip()

            if query.lower() in ['exit', 'quit', 'выход']:
                print("До свидания!")
                break

            if not query:
                continue

            print("Поиск и генерация ответа...")
            result = rag.answer(query)

            print("\n" + "=" * 60)
            print("ОТВЕТ:")
            print("=" * 60)
            print(result["answer"])

            print("\n" + "-" * 60)
            print("ИСТОЧНИКИ:")
            for i, source in enumerate(result["sources"], 1):
                print(f"\n{i}. Стр. {source['page']} - {source['chapter']}")
                if source.get('section'):
                    print(f"   Раздел: {source['section']}")
                print(f"   {source['text'][:150]}...")

        except KeyboardInterrupt:
            print("\nДо свидания!")
            break
        except Exception as e:
            print(f"Ошибка: {e}")


if __name__ == "__main__":
    main()