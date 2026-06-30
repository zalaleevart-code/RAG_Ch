# src/hybrid_search.py
import re
from typing import List, Dict, Tuple
from collections import defaultdict
from src.embedder import Embedder
from src.vector_store import VectorStore


class HybridSearch:
    def __init__(self, embedder: Embedder, vector_store: VectorStore):
        self.embedder = embedder
        self.vector_store = vector_store

        self.synonyms = {
            # --- Термины ---
            'транзакт': ['транзакция', 'объект', 'сообщение', 'заявка'],
            'тэб': ['блок', 'элемент', 'компонент', 'типовой элемент'],
            'композитный тэб': ['композитный блок', 'составной блок'],
            'элементарный тэб': ['элементарный блок', 'конечный блок', 'неделимый блок'],
            'структурная схема': ['графический редактор', 'блок-схема', 'схема модели', 'иерархическая схема'],
            'проект': ['gpss проект', 'имитационное исследование', 'дерево проекта'],
            'моделирующее ядро': ['gpss world core', 'ядро моделирования', 'исполняющая система'],
            'анимация': ['визуализация', 'оживление', 'ролик', 'анимационный ролик'],
            'целевые показатели': ['показатели', 'сча', 'системные атрибуты', 'мониторинг'],
            'отладка': ['отладчик', 'дебаг', 'исправление ошибок', 'поиск ошибок'],
            'имитационное моделирование': ['имитация', 'симуляция', 'моделирование систем'],
            'gpss studio': ['среда моделирования', 'gpss', 'alina gpss'],
            'стандартный отчет': ['gpss отчет', 'результаты моделирования', 'статистика'],
            'ролик динамики': ['динамика показателей', 'графики динамики'],
            'сча': ['системный числовой атрибут', 'числовой атрибут'],
            'библиотека тэбов': ['библиотека блоков', 'типовые решения'],
            'автономный модуль': ['exe модуль', 'исполняемый файл'],
            'имитационное приложение': ['приложение gpss', 'форма ввода', 'форма вывода'],

            # --- Действия ---
            'создать модель': ['разработать модель', 'конструирование модели', 'построить модель'],
            'сгенерировать текст модели': ['сборка модели', 'автоматическая генерация', 'трансляция'],
            'задать входы и выходы': ['описание входов', 'коннекторы', 'интерфейс тэба'],
            'добавить изображение': ['элемент изображение', 'графика на форме', 'картинка'],
            'создать анимацию': ['конструирование анимации', 'построение анимации'],
            'модель очереди': ['система массового обслуживания', 'смо'],
            'канатная дорога': ['подвесная дорога', 'транспортная система'],
        }

    def extract_keywords(self, query: str) -> List[str]:
        keywords = set()
        query_lower = query.lower()

        words = re.findall(r'[а-яa-z0-9]+', query_lower)
        keywords.update(words)

        for word in words:
            for term, syns in self.synonyms.items():
                if word in syns or word == term:
                    keywords.add(term)
                    keywords.update(syns)

        return list(keywords)

    def keyword_search(self, query: str, chunks: List[Dict], top_k: int = 10) -> List[Tuple[int, float]]:
        keywords = self.extract_keywords(query)
        if not keywords:
            return []

        scores = defaultdict(float)

        for idx, chunk in enumerate(chunks):
            text_lower = chunk['text'].lower()
            score = 0

            for keyword in keywords:
                # Прямое совпадение
                count = text_lower.count(keyword)
                if count > 0:
                    score += count * 2

                # Частичные совпадения (поиск частей слов)
                words_in_chunk = text_lower.split()
                for w in words_in_chunk:
                    if len(keyword) > 3 and keyword in w:
                        score += 0.5
                    if len(keyword) > 4 and w in keyword:
                        score += 0.3

            # Метаданные
            metadata = chunk.get('metadata', {})
            chapter = metadata.get('chapter', '').lower()
            section = metadata.get('section', '').lower()
            for keyword in keywords:
                if keyword in chapter or keyword in section:
                    score += 1.0

            if score > 0:
                scores[idx] = score

        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_scores[:top_k]

    def hybrid_search(self, query: str, k: int = 5) -> List[Dict]:
        chunks = self.vector_store.chunks

        query_embedding = self.embedder.encode_query(query)
        semantic_results = self.vector_store.search(query_embedding, k=k * 2)

        keyword_results = self.keyword_search(query, chunks, top_k=k * 2)

        combined = {}

        for result in semantic_results:
            idx = chunks.index(result) if result in chunks else None
            if idx is not None:
                combined[idx] = result
                combined[idx]['score'] = 1.0 - result.get('distance', 1.0)

        for idx, score in keyword_results:
            if idx in combined:
                combined[idx]['score'] = min(combined[idx]['score'] + 0.3, 1.0)
            else:
                chunk = chunks[idx].copy()
                chunk['score'] = min(score / 10, 1.0)
                combined[idx] = chunk

        sorted_results = sorted(combined.values(), key=lambda x: x.get('score', 0), reverse=True)
        return sorted_results[:k]