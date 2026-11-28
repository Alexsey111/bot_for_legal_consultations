"""Разбиение длинного ответа на части (QA-38).

Telegram не принимает сообщение длиннее 4096 символов: API отвечает
400 «message is too long». Проверяем, что функция режет текст на части,
каждая из которых проходит лимит, и ничего не теряет.
"""

import asyncio

import pytest

from main import send_long_message

MAX_LENGTH = 4096


class FakeMessage:
    def __init__(self):
        self.sent = []

    async def answer(self, text, parse_mode=None, **kwargs):
        self.sent.append(text)


def run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


def test_short_text_single_message():
    message = FakeMessage()
    run(send_long_message(message, "короткий ответ"))
    assert message.sent == ["короткий ответ"]


def test_long_text_split_by_lines():
    message = FakeMessage()
    text = "\n".join("строка номер %d" % i for i in range(400))
    run(send_long_message(message, text))
    assert len(message.sent) > 1
    assert all(len(part) <= MAX_LENGTH for part in message.sent)
    assert "".join(message.sent).replace("\n", "") == text.replace("\n", "")


def test_single_huge_line_split():
    """Ответ без переносов строк — самый частый случай от LLM."""
    message = FakeMessage()
    text = "а" * 5000
    run(send_long_message(message, text))
    assert len(message.sent) >= 2
    for part in message.sent:
        assert len(part) <= MAX_LENGTH, f"часть длиной {len(part)} не пройдёт лимит Telegram"
    assert "".join(message.sent) == text


def test_exact_limit_not_split():
    message = FakeMessage()
    text = "б" * MAX_LENGTH
    run(send_long_message(message, text))
    assert len(message.sent) == 1
