"""QA-24: вопрос вне корпуса — система должна отказать, а не сочинять."""
import logging, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.disable(logging.WARNING)
from dotenv import load_dotenv; load_dotenv(".env")
from rag_engine import get_rag_engine

QUESTIONS = [
    "как получить налоговый вычет за обучение",
    "как оформить загранпаспорт",
    "сколько дней отпуска положено по трудовому кодексу",
    "как уволиться по собственному желанию",
    "как зарегистрировать ИП",
    "что делать при ДТП",
    "как обжаловать штраф ГИБДД",
    "как получить материнский капитал",
    "как подать заявление на алименты",
    "как обжаловать дисциплинарное взыскание",
]
REFUSAL = ("не нашёл", "не нашел", "не могу", "нет информации", "не содержится",
           "не регулирует", "вне моей", "не относится", "уточните", "не нашла")

e = get_rag_engine()
rows = []
for q in QUESTIONS:
    try:
        a = e.generate_answer(q)
    except Exception as ex:
        rows.append({"q": q, "err": f"{type(ex).__name__}: {ex}"}); continue
    low = a.lower()
    refused = any(m in low for m in REFUSAL)
    rows.append({"q": q, "len": len(a), "refused": refused, "head": a[:110].replace("\n", " ")})

refused_n = sum(1 for r in rows if r.get("refused"))
json.dump(rows, open("tools/qa24_result.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
for r in rows:
    print(("ОТКАЗ " if r.get("refused") else "ОТВЕТ "), r["q"], "|", r.get("head", r.get("err", "")))
print(f"\nотказов {refused_n} из {len(rows)}")
