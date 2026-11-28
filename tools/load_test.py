"""Нагрузочный прогон без Telegram: 1000 уникальных вопросов через RAG.

Зачем так, а не через бота: Telegram ограничивает частоту сообщений
(для одного чата порядка одного в секунду, плюс антиспам на аккаунт),
а собственный лимит бота — 10 запросов в 60 секунд, то есть 1000 вопросов
через мессенджер растянулись бы на 100 минут и рисковали блокировкой аккаунта.
Нагрузка на поиск и генерацию проверяется прямым вызовом движка.

    python tools/load_test.py --n 1000 --llm 30
"""

import argparse
import json
import os
import random
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv(".env")

import logging

logging.disable(logging.WARNING)

from rag_engine import get_rag_engine

TEMPLATES = [
    "что регулирует {t}",
    "какие права и обязанности по теме {t}",
    "что говорит закон про {t}",
    "как применяется норма о {t}",
    "какие последствия нарушения правил о {t}",
    "когда можно отказаться от {t}",
]


def build_questions(engine, count: int) -> list:
    """Уникальные вопросы по названиям статей корпуса.

    Номер статьи в вопросе не используется: такие запросы уходят в прямой
    поиск по метаданным и не нагружают эмбеддинг, гибридный поиск и реранкер.
    """
    collection = engine.db.vector_db._collection
    sample = collection.get(limit=3000, include=["documents"])
    titles = []
    for text in sample.get("documents") or []:
        match = re.match(r"\s*Статья\s+[\d.\-]+\s*\.\s*([^\n]{5,110})", text or "")
        if match:
            title = re.sub(r"\s+", " ", match.group(1)).strip(" .;:")
            if 5 < len(title) < 110:
                titles.append(title.lower())
    titles = sorted(set(titles))
    if not titles:
        titles = ["договор дарения", "договор займа", "купля-продажа"]

    questions, seen = [], set()
    while len(questions) < count:
        text = random.choice(TEMPLATES).format(t=random.choice(titles))
        if text not in seen:
            seen.add(text)
            questions.append(text)
        if len(seen) > count * 20:
            break
    return questions


def percentile(values: list, p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(int(len(ordered) * p / 100), len(ordered) - 1)
    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--llm", type=int, default=0,
                        help="сколько вопросов прогнать через модель целиком")
    parser.add_argument("--out", default="tools/load_test_result.json")
    args = parser.parse_args()

    engine = get_rag_engine()
    questions = build_questions(engine, args.n)
    print(f"вопросов: {len(questions)} (уникальных: {len(set(questions))})")

    timings, errors, empty, answers = [], [], 0, []
    started = time.time()

    for i, question in enumerate(questions, 1):
        t0 = time.time()
        try:
            query_type = engine.enhanced_analyzer.analyze(question)
            docs, _ = engine.retrieve_documents(question, query_type)
            if not docs:
                empty += 1
            timings.append(time.time() - t0)
        except Exception as exc:  # noqa: BLE001 - нагрузочный прогон считает любые сбои
            errors.append(f"{type(exc).__name__}: {str(exc)[:80]}")
        if i % 100 == 0:
            print(f"  {i}/{len(questions)}  p50={percentile(timings, 50):.2f}s  "
                  f"ошибок={len(errors)}  пусто={empty}")

    retrieval_time = time.time() - started

    if args.llm:
        print(f"\nгенерация ответов через модель: {args.llm} вопросов")
        for question in questions[: args.llm]:
            t0 = time.time()
            try:
                answer = engine.generate_answer(question)
                answers.append(len(answer))
                timings.append(time.time() - t0)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"llm {type(exc).__name__}: {str(exc)[:80]}")

    result = {
        "questions": len(questions),
        "llm_answers": len(answers),
        "retrieval_seconds_total": round(retrieval_time, 1),
        "p50": round(percentile(timings, 50), 3),
        "p95": round(percentile(timings, 95), 3),
        "max": round(max(timings), 3) if timings else 0,
        "mean": round(statistics.mean(timings), 3) if timings else 0,
        "errors": len(errors),
        "error_samples": errors[:5],
        "empty_retrieval": empty,
        "cache_size": len(engine.cache.cache) if hasattr(engine.cache, "cache") else None,
        "answer_len_min": min(answers) if answers else None,
        "answer_len_max": max(answers) if answers else None,
    }

    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
