"""Разбор даты и времени для записи на консультацию.

Вынесено из main.py, чтобы проверялось тестами без запуска бота.
Оба парсера возвращают кортеж (ok, значение, причина_ошибки).
"""

import re
from datetime import datetime, timedelta

DATE_FORMAT = "%d.%m.%Y"
MAX_DAYS_AHEAD = 365
WORKDAY_START = 8
WORKDAY_END = 20

TIME_WORDS = {
    "утро": "10:00",
    "утром": "10:00",
    "день": "14:00",
    "днём": "14:00",
    "днем": "14:00",
    "вечер": "18:00",
    "вечером": "18:00",
}


def parse_user_date(user_input):
    """Разбирает дату. Возвращает (ok, 'дд.мм.гггг', None) или (False, None, причина)."""
    text = (user_input or "").strip().lower()
    today = datetime.now().date()

    if text in ("сегодня", "today"):
        return True, today.strftime(DATE_FORMAT), None
    if text in ("завтра", "tomorrow"):
        return True, (today + timedelta(days=1)).strftime(DATE_FORMAT), None
    if text == "послезавтра":
        return True, (today + timedelta(days=2)).strftime(DATE_FORMAT), None

    if not re.fullmatch(r"\d{1,2}[.\-/]\d{1,2}[.\-/]\d{4}", text):
        return False, None, "не понял дату"

    normalized = text.replace("-", ".").replace("/", ".")
    try:
        day = datetime.strptime(normalized, DATE_FORMAT).date()
    except ValueError:
        return False, None, "такой даты нет"

    if day < today:
        return False, None, "эта дата уже прошла"
    if day > today + timedelta(days=MAX_DAYS_AHEAD):
        return False, None, "слишком далёкая дата, выберите в пределах года"

    return True, day.strftime(DATE_FORMAT), None


def parse_user_time(user_input):
    """Разбирает время. Возвращает (ok, 'ЧЧ:ММ', None) или (False, None, причина)."""
    text = (user_input or "").strip().lower()

    if text in TIME_WORDS:
        return True, TIME_WORDS[text], None

    match = re.fullmatch(r"(\d{1,2})[:.](\d{2})", text)
    if not match:
        return False, None, "не понял время"

    hours, minutes = int(match.group(1)), int(match.group(2))
    if hours > 23 or minutes > 59:
        return False, None, "такого времени нет"
    if hours < WORKDAY_START or hours > WORKDAY_END:
        return False, None, "консультации идут с 8:00 до 20:00"

    return True, f"{hours:02d}:{minutes:02d}", None
