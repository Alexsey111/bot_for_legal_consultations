"""Открытые (незашифрованные) записи не должны ломать экспорт данных.

DEF-024: /mydata отдавал пустые username/first_name, потому что
decrypt_field пытался расшифровать открытый текст и падал с InvalidToken.
"""

import sqlite3

from security import FieldLevelEncryptionWrapper


def _wrapper(tmp_path):
    return FieldLevelEncryptionWrapper(str(tmp_path / "legal_bot.db"))


def test_plaintext_returned_as_is(tmp_path):
    w = _wrapper(tmp_path)
    assert w.decrypt_field("AlexPerm72", "username") == "AlexPerm72"
    assert w.decrypt_field("Алексей", "first_name") == "Алексей"


def test_none_stays_none(tmp_path):
    assert _wrapper(tmp_path).decrypt_field(None, "phone") is None  # type: ignore[arg-type]


def test_empty_string_stays_empty(tmp_path):
    assert _wrapper(tmp_path).decrypt_field("", "comment") == ""


def test_ciphertext_is_detected(tmp_path):
    w = _wrapper(tmp_path)
    assert w._looks_encrypted("1:gAAAAABpQwErT9k") is True
    assert w._looks_encrypted("AlexPerm72") is False


def test_roundtrip(tmp_path):
    w = _wrapper(tmp_path)
    encrypted = w.encrypt_field("+79001234567", "phone")
    assert w._looks_encrypted(encrypted) is True
    assert w.decrypt_field(encrypted, "phone") == "+79001234567"
