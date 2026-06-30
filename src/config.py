# src/config.py
import os
from pathlib import Path

# Пути
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
FAISS_INDEX_DIR = OUTPUT_DIR / "faiss_index"

# Создаем папки если их нет
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
FAISS_INDEX_DIR.mkdir(exist_ok=True)

# Путь к PDF
PDF_PATH = DATA_DIR / "Руководство_пользователя_GPSS_STUDIO_v2025.pdf"

# Настройки чанков
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# Модель эмбеддингов
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

# LLM модель (через Ollama)
LLM_MODEL = "qwen2.5:7b"  # или "llama3.2:3b" для более легкой

# Количество релевантных чанков для поиска
TOP_K = 5