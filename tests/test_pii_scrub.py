"""Маскирование ПД в тексте вопроса (DEF-025)."""

import pytest

from pii_scrub import mask_pii, strip_pii_scaffolding

PHRASE = "меня зовут Иван, телефон +7 999 123-45-67, хочу подарить квартиру сыну"


def test_phone_and_name_found():
    _, found = mask_pii(PHRASE)
    assert found["phone"] == "+79991234567"
    assert found["name"] == "Иван"


def test_phone_removed_from_text():
    masked, _ = mask_pii(PHRASE)
    assert "999" not in masked
    assert "123-45-67" not in masked
    assert "[ТЕЛЕФОН]" in masked


@pytest.mark.parametrize(
    "raw",
    ["+7 999 123-45-67", "89991234567", "8 (999) 123-45-67", "7-999-123-45-67"],
)
def test_phone_formats(raw):
    _, found = mask_pii(f"мой номер {raw}")
    assert found["phone"] == "+79991234567" or found["phone"].startswith("8999")


def test_email_masked():
    masked, found = mask_pii("пишите на ivan.petrov@example.ru, вопрос про дарение")
    assert found["email"] == "ivan.petrov@example.ru"
    assert "ivan.petrov" not in masked


def test_snils_masked():
    masked, found = mask_pii("снилс 123-456-789 00 что делать")
    assert "snils" in found
    assert "123-456-789" not in masked


def test_no_pii_untouched():
    text = "что такое дарение по статье 572"
    masked, found = mask_pii(text)
    assert masked == text
    assert found == {}


def test_scaffolding_stripped():
    masked, _ = mask_pii(PHRASE)
    cleaned = strip_pii_scaffolding(masked)
    assert "Иван" not in cleaned
    assert "телефон" not in cleaned.lower()
    assert "подарить квартиру" in cleaned


def test_question_without_pii_kept():
    text = "хочу купить квартиру"
    assert strip_pii_scaffolding(mask_pii(text)[0]) == text
