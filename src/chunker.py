# src/chunker.py
import json
import re
from typing import List, Dict
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import CHUNK_SIZE, CHUNK_OVERLAP, OUTPUT_DIR
from src.pdf_processor import PDFProcessor


class Chunker:
    def __init__(self, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

        self.terminology = {}
        self.chunks_cache_path = OUTPUT_DIR / "chunks.json"

    def detect_chunk_type(self, text: str) -> str:
        """Определение типа чанка"""
        patterns = {
            'concept': r'(термин|определение|понятие|сокращение|называется|это)',
            'instruction': r'(как|создать|сделать|шаг|последовательность|алгоритм|настройка|запуск)',
            'example': r'(пример|допустим|рассмотрим|рис\.|табл\.|например)',
            'reference': r'(состоит|включает|содержит|представляет|является)'
        }

        text_lower = text.lower()
        for chunk_type, pattern in patterns.items():
            if re.search(pattern, text_lower, re.I):
                return chunk_type
        return 'reference'

    def extract_keywords(self, text: str, chapter: str = "", section: str = "") -> List[str]:
        """Извлечение ключевых слов"""
        keywords = set()

        if chapter:
            keywords.add(chapter.replace("Глава", "").strip())
        if section:
            keywords.add(section.strip())

        term_patterns = [
            r'\b(ТЭБ|транзакт|блок|модель|схема)\b',
            r'\b(GPSS|GPSS Studio|GPSS World Core)\b',
            r'\b(композитный|элементарный|структурный|иерархия)\b',
            r'\b(отладка|отладчик|дебаг|ошибка|исправление)\b',
            r'\b(проект|имитационное исследование|моделирование)\b',
            r'\b(генерация|сборка|трансляция|компиляция)\b',
            r'\b(анимация|визуализация|ролик|динамика)\b',
            r'\b(вход|выход|коннектор|порт)\b',
            r'\b(ядро|исполнение|моделирующее)\b',
            r'\b(отчет|результат|статистика|вывод)\b',
            r'\b(фактор|показатель|атрибут|параметр)\b',
            r'\b(очередь|память|устройство|ресурс)\b',
            r'\b(схема|структура|диаграмма|блок-схема)\b',
            r'\b(приложение|модуль|форма|диалог)\b',
        ]

        for pattern in term_patterns:
            matches = re.findall(pattern, text, re.I)
            keywords.update([m.lower() for m in matches])

        blocks = ['GENERATE', 'ADVANCE', 'SEIZE', 'RELEASE', 'QUEUE',
                  'DEPART', 'ENTER', 'LEAVE', 'TERMINATE', 'TRANSFER',
                  'TEST', 'GATE', 'SPLIT', 'ASSEMBLE', 'GATHER',
                  'LINK', 'UNLINK', 'SCAN', 'SELECT', 'LOOP', 'ALTER']

        for block in blocks:
            if block in text.upper():
                keywords.add(block.lower())

        return list(keywords)

    def chunks_exist(self) -> bool:
        """Проверка существования сохраненных чанков"""
        return self.chunks_cache_path.exists()

    def load_chunks(self, input_path=None) -> List[Dict]:
        """Загрузка чанков из JSON"""
        if input_path is None:
            input_path = self.chunks_cache_path

        if not input_path.exists():
            print(f"Файл чанков не найден: {input_path}")
            return []

        with open(input_path, 'r', encoding='utf-8') as f:
            chunks = json.load(f)

        print(f"Загружено {len(chunks)} чанков из {input_path}")
        return chunks

    def create_chunks(self, pdf_path=None, force_recreate=False) -> List[Dict]:
        """
        Основной метод создания чанков из PDF с кешированием.

        Args:
            pdf_path: путь к PDF файлу
            force_recreate: принудительное пересоздание чанков

        Returns:
            List[Dict]: список чанков
        """
        # Если чанки уже существуют и не требуется принудительное обновление
        if not force_recreate and self.chunks_exist():
            return self.load_chunks()

        print("Создание чанков из PDF...")
        processor = PDFProcessor(pdf_path)
        doc = processor.doc

        if not doc:
            processor.load_pdf()
            doc = processor.doc

        chunks = []
        current_chapter = "Введение"
        current_section = "Общее"

        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()

            if not text.strip():
                continue

            lines = text.split('\n')
            for line in lines[:10]:
                if re.search(r'^Глава\s+\d+\.', line):
                    current_chapter = line.strip()
                elif re.search(r'^\d+\.\d+\.', line):
                    current_section = line.strip()

            page_chunks = self.text_splitter.split_text(text)

            for i, chunk_text in enumerate(page_chunks):
                if len(chunk_text.strip()) < 50:
                    continue

                chunk_type = self.detect_chunk_type(chunk_text)
                keywords = self.extract_keywords(chunk_text, current_chapter, current_section)

                chunks.append({
                    "id": f"ch_{page_num + 1:03d}_{i:03d}",
                    "text": chunk_text,
                    "metadata": {
                        "chapter": current_chapter,
                        "section": current_section,
                        "page": page_num + 1,
                        "type": chunk_type,
                        "keywords": keywords,
                    }
                })

        processor.close()
        print(f"Создано {len(chunks)} чанков")

        # Сохраняем чанки в кеш
        self.save_chunks(chunks)
        return chunks

    def save_chunks(self, chunks: List[Dict], output_path=None):
        """Сохранение чанков в JSON"""
        if output_path is None:
            output_path = self.chunks_cache_path

        # Создаем папку если её нет
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)

        print(f"Чанки сохранены в {output_path}")
        return output_path


if __name__ == "__main__":
    chunker = Chunker()
    chunks = chunker.create_chunks()

    if chunks:
        print("\nПример чанка:")
        print(json.dumps(chunks[0], ensure_ascii=False, indent=2)[:500] + "...")