# test_system.py
import json
import time
from pathlib import Path
from typing import List, Dict, Tuple
from datetime import datetime
from src.rag_engine import RAGEngine
from src.config import PDF_PATH


class RAGTester:
    def __init__(self):
        self.rag = RAGEngine()
        self.results = []
        self.total_questions = 0
        self.found_answers = 0
        self.not_found = 0

    def load_test_questions(self, file_path: str = None) -> List[Dict]:
        """
        Загрузка тестовых вопросов.
        Можно создать свой файл questions.json или использовать встроенный набор.
        """
        if file_path and Path(file_path).exists():
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)

        # Встроенный набор тестовых вопросов (50+)
        return self._get_default_questions()

    def _get_default_questions(self) -> List[Dict]:
        """Стандартный набор вопросов для тестирования"""
        return [
            # === ТЕРМИНЫ (20 вопросов) ===
            {"category": "terms", "question": "Что такое транзакт?",
             "keywords": ["транзакт", "объект", "моделирование"]},
            {"category": "terms", "question": "Что такое ТЭБ?", "keywords": ["ТЭБ", "элемент", "блок"]},
            {"category": "terms", "question": "Что такое структурная схема?",
             "keywords": ["структурная", "схема", "модель"]},
            {"category": "terms", "question": "Что такое отладка?", "keywords": ["отладка", "ошибки", "исправление"]},
            {"category": "terms", "question": "Что такое имитационное моделирование?",
             "keywords": ["имитационное", "моделирование", "система"]},
            {"category": "terms", "question": "Что такое GPSS Studio?", "keywords": ["GPSS", "Studio", "среда"]},
            {"category": "terms", "question": "Что такое композитный ТЭБ?", "keywords": ["композитный", "ТЭБ", "блок"]},
            {"category": "terms", "question": "Что такое элементарный ТЭБ?",
             "keywords": ["элементарный", "ТЭБ", "блок"]},
            {"category": "terms", "question": "Что такое транзакт в GPSS?", "keywords": ["транзакт", "GPSS", "объект"]},
            {"category": "terms", "question": "Что такое проект в GPSS Studio?",
             "keywords": ["проект", "GPSS", "Studio"]},
            {"category": "terms", "question": "Что такое моделирующее ядро?",
             "keywords": ["моделирующее", "ядро", "GPSS"]},
            {"category": "terms", "question": "Что такое библиотека ТЭБов?",
             "keywords": ["библиотека", "ТЭБ", "стандартный"]},
            {"category": "terms", "question": "Что такое стандартный отчет?",
             "keywords": ["стандартный", "отчет", "GPSS"]},
            {"category": "terms", "question": "Что такое анимация в GPSS Studio?",
             "keywords": ["анимация", "визуализация", "GPSS"]},
            {"category": "terms", "question": "Что такое ролик динамики?",
             "keywords": ["ролик", "динамика", "эксперимент"]},
            {"category": "terms", "question": "Что такое факторы в эксперименте?",
             "keywords": ["факторы", "эксперимент", "вариация"]},
            {"category": "terms", "question": "Что такое целевые показатели?",
             "keywords": ["целевые", "показатели", "анализ"]},
            {"category": "terms", "question": "Что такое СЧА?", "keywords": ["СЧА", "системный", "атрибут"]},
            {"category": "terms", "question": "Что такое имитационное приложение?",
             "keywords": ["имитационное", "приложение", "GPSS"]},
            {"category": "terms", "question": "Что такое автономный модуль?",
             "keywords": ["автономный", "модуль", "EXE"]},

            # === ПРАКТИЧЕСКИЕ ВОПРОСЫ (20 вопросов) ===
            {"category": "practical", "question": "Как создать модель в GPSS Studio?",
             "keywords": ["создать", "модель", "GPSS"]},
            {"category": "practical", "question": "Как запустить моделирование?",
             "keywords": ["запустить", "моделирование", "эксперимент"]},
            {"category": "practical", "question": "Как отлаживать модель?",
             "keywords": ["отлаживать", "модель", "отладчик"]},
            {"category": "practical", "question": "Как создать структурную схему?",
             "keywords": ["создать", "структурная", "схема"]},
            {"category": "practical", "question": "Как задать входы и выходы ТЭБа?",
             "keywords": ["входы", "выходы", "ТЭБ"]},
            {"category": "practical", "question": "Как сгенерировать текст модели?",
             "keywords": ["сгенерировать", "текст", "модель"]},
            {"category": "practical", "question": "Как настроить моделирование?",
             "keywords": ["настройка", "моделирование", "параметры"]},
            {"category": "practical", "question": "Как создать проект?", "keywords": ["создать", "проект", "GPSS"]},
            {"category": "practical", "question": "Как открыть существующий проект?",
             "keywords": ["открыть", "проект", "GPSS"]},
            {"category": "practical", "question": "Как добавить библиотеку ТЭБов?",
             "keywords": ["добавить", "библиотека", "ТЭБ"]},
            {"category": "practical", "question": "Как настроить мониторинг?",
             "keywords": ["настройка", "мониторинг", "показатели"]},
            {"category": "practical", "question": "Как запустить серию экспериментов?",
             "keywords": ["серия", "эксперименты", "план"]},
            {"category": "practical", "question": "Как проанализировать результаты?",
             "keywords": ["анализ", "результаты", "эксперимент"]},
            {"category": "practical", "question": "Как создать форму ввода данных?",
             "keywords": ["форма", "ввод", "данные"]},
            {"category": "practical", "question": "Как создать форму вывода?",
             "keywords": ["форма", "вывод", "результаты"]},
            {"category": "practical", "question": "Как добавить изображение на форму?",
             "keywords": ["изображение", "форма", "дизайн"]},
            {"category": "practical", "question": "Как создать анимацию?",
             "keywords": ["анимация", "создать", "визуализация"]},
            {"category": "practical", "question": "Как настроить отчет?", "keywords": ["отчет", "настройка", "шаблон"]},
            {"category": "practical", "question": "Как подключить C# библиотеку?",
             "keywords": ["C#", "библиотека", "подключение"]},
            {"category": "practical", "question": "Как сгенерировать EXE модуль?",
             "keywords": ["EXE", "модуль", "автономный"]},

            # === ВОПРОСЫ ПО ПРИМЕРАМ (10 вопросов) ===
            {"category": "examples", "question": "Как создать модель железнодорожного участка?",
             "keywords": ["железнодорожный", "участок", "модель"]},
            {"category": "examples", "question": "Как работает модель очереди в банке?",
             "keywords": ["очередь", "банк", "обслуживание"]},
            {"category": "examples", "question": "Как создать модель парковки?",
             "keywords": ["парковка", "модель", "GPSS"]},
            {"category": "examples", "question": "Как создать модель столовой?",
             "keywords": ["столовая", "модель", "GPSS"]},
            {"category": "examples", "question": "Как создать модель уборки зерновых?",
             "keywords": ["уборка", "зерновые", "модель"]},
            {"category": "examples", "question": "Как создать модель производства?",
             "keywords": ["производство", "модель", "GPSS"]},
            {"category": "examples", "question": "Как создать модель канатной дороги?",
             "keywords": ["канатная", "дорога", "модель"]},
            {"category": "examples", "question": "Как создать модель сервисного обслуживания?",
             "keywords": ["сервисный", "обслуживание", "модель"]},
            {"category": "examples", "question": "Как создать модель транспортной системы?",
             "keywords": ["транспортная", "система", "модель"]},
            {"category": "examples", "question": "Как создать модель агропромышленного парка?",
             "keywords": ["агропромышленный", "парк", "модель"]},
        ]

    def evaluate_answer(self, question: Dict, answer: Dict) -> Dict:
        """Оценка качества ответа"""
        result = {
            "question": question["question"],
            "category": question["category"],
            "answer": answer["answer"],
            "has_answer": "нет информации" not in answer["answer"].lower(),
            "sources_count": len(answer.get("sources", [])),
            "sources": answer.get("sources", []),
            "keywords_found": [],
            "score": 0
        }

        # Проверка наличия ключевых слов в ответе
        keywords = question.get("keywords", [])
        found_keywords = []
        for keyword in keywords:
            if keyword.lower() in answer["answer"].lower():
                found_keywords.append(keyword)

        result["keywords_found"] = found_keywords
        result["keywords_match_rate"] = len(found_keywords) / len(keywords) if keywords else 0

        # Общая оценка (0-100)
        score = 0
        if result["has_answer"]:
            score += 40
        if result["sources_count"] > 0:
            score += min(result["sources_count"] * 10, 30)
        if result["keywords_match_rate"] > 0:
            score += min(result["keywords_match_rate"] * 30, 30)

        result["score"] = min(score, 100)
        return result

    def run_tests(self, questions: List[Dict] = None, k: int = 5) -> List[Dict]:
        """Запуск тестов"""
        if questions is None:
            questions = self.load_test_questions()

        print(f"\n Начинаем тестирование системы...")
        print(f" Всего вопросов: {len(questions)}")
        print("=" * 60)

        self.total_questions = len(questions)
        self.results = []

        # Сначала инициализация RAG (если еще не инициализирована)
        if not hasattr(self.rag, 'hybrid_search') or self.rag.hybrid_search is None:
            print(" Инициализация RAG системы...")
            self.rag.initialize_from_pdf()
            print(" Готово!\n")

        start_time = time.time()

        for i, q in enumerate(questions, 1):
            print(f"[{i}/{len(questions)}] {q['question'][:50]}...", end=" ")

            try:
                answer = self.rag.answer(q["question"], k=k)
                result = self.evaluate_answer(q, answer)
                self.results.append(result)

                if result["has_answer"]:
                    self.found_answers += 1
                    print(f" (найдено, источников: {result['sources_count']})")
                else:
                    self.not_found += 1
                    print(" (не найдено)")

            except Exception as e:
                print(f" Ошибка: {e}")
                self.results.append({
                    "question": q["question"],
                    "category": q["category"],
                    "answer": f"Ошибка: {e}",
                    "has_answer": False,
                    "sources_count": 0,
                    "score": 0
                })
                self.not_found += 1

        elapsed_time = time.time() - start_time

        print("\n" + "=" * 60)
        print(" РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ")
        print("=" * 60)
        print(f" Найдено ответов: {self.found_answers} ({self.found_answers / len(questions) * 100:.1f}%)")
        print(f" Не найдено: {self.not_found} ({self.not_found / len(questions) * 100:.1f}%)")
        print(f" Время выполнения: {elapsed_time:.1f} сек")
        print(f" Среднее время на вопрос: {elapsed_time / len(questions):.1f} сек")

        return self.results

    def generate_report(self, output_file: str = "test_report.json") -> Dict:
        """Генерация отчета по результатам тестирования"""
        if not self.results:
            return {"error": "Сначала запустите тесты (run_tests)"}

        categories = {}
        for r in self.results:
            cat = r.get("category", "unknown")
            if cat not in categories:
                categories[cat] = {"total": 0, "found": 0, "scores": []}
            categories[cat]["total"] += 1
            if r.get("has_answer", False):
                categories[cat]["found"] += 1
            categories[cat]["scores"].append(r.get("score", 0))

        report = {
            "timestamp": datetime.now().isoformat(),
            "total_questions": len(self.results),
            "found_answers": self.found_answers,
            "not_found": self.not_found,
            "success_rate": self.found_answers / len(self.results) * 100 if self.results else 0,
            "average_score": sum(r.get("score", 0) for r in self.results) / len(self.results) if self.results else 0,
            "categories": {},
            "bad_questions": [
                r["question"] for r in self.results
                if not r.get("has_answer", False) or r.get("score", 0) < 50
            ],
            "detailed_results": self.results
        }

        for cat, data in categories.items():
            report["categories"][cat] = {
                "total": data["total"],
                "found": data["found"],
                "success_rate": data["found"] / data["total"] * 100,
                "average_score": sum(data["scores"]) / len(data["scores"]) if data["scores"] else 0
            }

        # Сохраняем отчет
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        print(f"\n Отчет сохранен в {output_file}")
        return report


def main():
    """Главная функция для запуска тестирования"""
    print("=" * 60)
    print("🧪 ИИ-консультант по ALINA GPSS — Тестирование")
    print("=" * 60)

    tester = RAGTester()

    # Проверка наличия PDF
    if not PDF_PATH.exists():
        print(f" PDF не найден: {PDF_PATH}")
        return

    # Запуск тестов
    results = tester.run_tests(k=5)

    # Генерация отчета
    report = tester.generate_report("test_report.json")

    print("\n📊 КАТЕГОРИИ:")
    for cat, data in report["categories"].items():
        print(f"\n  {cat.upper()}:")
        print(f"    Всего: {data['total']}")
        print(f"    Найдено: {data['found']} ({data['success_rate']:.1f}%)")
        print(f"    Средняя оценка: {data['average_score']:.1f}")

    if report["bad_questions"]:
        print(f"\n Вопросы, на которые не найден ответ или качество низкое ({len(report['bad_questions'])} шт.):")
        for q in report["bad_questions"][:10]:  # Показываем первые 10
            print(f"  - {q[:80]}...")
        if len(report["bad_questions"]) > 10:
            print(f"  ... и еще {len(report['bad_questions']) - 10} вопросов")


if __name__ == "__main__":
    main()