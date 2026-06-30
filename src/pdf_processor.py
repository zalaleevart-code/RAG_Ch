# src/pdf_processor.py
import fitz  # PyMuPDF
from src.config import PDF_PATH
import re


class PDFProcessor:
    def __init__(self, pdf_path=None):
        self.pdf_path = pdf_path or PDF_PATH
        self.doc = None

    def load_pdf(self):
        """Загрузка PDF документа"""
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF не найден: {self.pdf_path}")

        self.doc = fitz.open(self.pdf_path)
        print(f"✅ Загружено {len(self.doc)} страниц")
        return self.doc

    def extract_text(self, page_num=None):
        """Извлечение текста с конкретной страницы или со всех"""
        if not self.doc:
            self.load_pdf()

        if page_num is not None:
            page = self.doc[page_num]
            return page.get_text()

        # Извлекаем текст со всех страниц
        full_text = ""
        for page_num in range(len(self.doc)):
            page = self.doc[page_num]
            text = page.get_text()
            if text.strip():
                full_text += f"\n--- Page {page_num + 1} ---\n"
                full_text += text

        return full_text

    def extract_metadata(self):
        """Извлечение метаданных PDF"""
        if not self.doc:
            self.load_pdf()
        return self.doc.metadata

    def get_page_count(self):
        """Получить количество страниц"""
        if not self.doc:
            self.load_pdf()
        return len(self.doc)

    def close(self):
        """Закрыть документ"""
        if self.doc:
            self.doc.close()


# Тест
if __name__ == "__main__":
    processor = PDFProcessor()
    print(f"📄 Страниц: {processor.get_page_count()}")
    print(f"📋 Метаданные: {processor.extract_metadata()}")
    text = processor.extract_text(page_num=2)  # Страница 3 (индекс 2)
    print(f"📝 Текст страницы 3: {text[:500]}...")