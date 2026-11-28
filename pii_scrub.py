"""Извлечение и маскирование персональных данных в тексте вопроса.

DEF-025: бот брал имя из профиля Telegram, телефон из свободного текста
не сохранял вовсе, а сам текст с ПД уходил в модель целиком.

Правила простые и проверяемые: то, что не удалось разобрать, остаётся как есть,
но телефон, почта, СНИЛС, паспорт и ФИО из оборота «меня зовут …» вырезаются.
"""

import re

PHONE_PATTERN = re.compile(
    r"(?<![\d])(?:\+7|8|7)[\s\-\(\)]*\d{3}[\s\-\(\)]*\d{3}[\s\-]?\d{2}[\s\-]?\d{2}(?![\d])"
)
EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
SNILS_PATTERN = re.compile(r"(?<!\d)\d{3}[\s\-]?\d{3}[\s\-]?\d{3}[\s\-]?\d{2}(?!\d)")
PASSPORT_PATTERN = re.compile(r"(?<!\d)\d{2}\s?\d{2}\s?№?\s?\d{6}(?!\d)")
NAME_PATTERN = re.compile(
    r"(?:меня зовут|моё имя|мое имя|я)\s+([А-ЯЁA-Z][а-яёa-z]{2,20})", re.IGNORECASE
)

PLACEHOLDERS = {
    "phone": "[ТЕЛЕФОН]",
    "email": "[ПОЧТА]",
    "snils": "[СНИЛС]",
    "passport": "[ПАСПОРТ]",
    "name": "ИМЯ",
}


def normalize_phone(raw: str) -> str:
    """Приводит российский номер к виду +7XXXXXXXXXX."""
    digits = re.sub(r"\D", "", raw or "")
    if len(digits) == 11 and digits[0] in "78":
        return "+7" + digits[1:]
    if len(digits) == 10:
        return "+7" + digits
    return raw


def mask_pii(text: str) -> tuple:
    """Возвращает (текст без ПД, найденные значения).

    Найденные значения нужны вызывающему коду, чтобы сохранить их
    в зашифрованном виде, а не потерять.
    """
    if not text:
        return text, {}

    found = {}
    masked = text

    match = PHONE_PATTERN.search(masked)
    if match:
        found["phone"] = normalize_phone(match.group(0))
        masked = masked[: match.start()] + PLACEHOLDERS["phone"] + masked[match.end():]

    match = EMAIL_PATTERN.search(masked)
    if match:
        found["email"] = match.group(0)
        masked = masked[: match.start()] + PLACEHOLDERS["email"] + masked[match.end():]

    match = SNILS_PATTERN.search(masked)
    if match and "phone" not in found:
        found["snils"] = match.group(0)
        masked = masked[: match.start()] + PLACEHOLDERS["snils"] + masked[match.end():]

    match = PASSPORT_PATTERN.search(masked)
    if match:
        found["passport"] = match.group(0)
        masked = masked[: match.start()] + PLACEHOLDERS["passport"] + masked[match.end():]

    match = NAME_PATTERN.search(masked)
    if match:
        found["name"] = match.group(1)
        masked = masked[: match.start()] + "меня зовут " + PLACEHOLDERS["name"] + masked[match.end():]

    return masked, found


def strip_pii_scaffolding(text: str) -> str:
    """Убирает служебные обороты, оставшиеся после маскировки.

    «меня зовут ИМЯ, телефон [ТЕЛЕФОН], хочу подарить квартиру сыну» → 
    «хочу подарить квартиру сыну»: поиск идёт по существу вопроса.
    """
    cleaned = re.sub(
        r"(?:меня зовут|моё имя|мое имя)\s+\S+\s*,?|телефон\s*\[ТЕЛЕФОН\]\s*,?",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;.-")
    return cleaned or text
