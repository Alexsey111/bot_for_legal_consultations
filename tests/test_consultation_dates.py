"""Тесты разбора даты и времени записи на консультацию (DEF-022)."""

from datetime import datetime, timedelta

import pytest

from consultation_parsing import parse_user_date, parse_user_time


def _date(days_ahead):
    return (datetime.now().date() + timedelta(days=days_ahead)).strftime("%d.%m.%Y")


@pytest.mark.parametrize("raw", ["32.13.2026", "31.02.2027", "00.00.0000", "абракадабра", "", None])
def test_junk_date_rejected(raw):
    ok, value, error = parse_user_date(raw)
    assert ok is False
    assert value is None
    assert error


def test_past_date_rejected():
    ok, value, error = parse_user_date("01.01.2020")
    assert ok is False
    assert error == "эта дата уже прошла"


def test_far_future_rejected():
    ok, value, error = parse_user_date(_date(400))
    assert ok is False
    assert "пределах года" in error


def test_valid_date_accepted():
    ok, value, error = parse_user_date(_date(3))
    assert ok is True
    assert error is None
    assert value == _date(3)


def test_relative_dates_accepted():
    assert parse_user_date("завтра") == (True, _date(1), None)
    assert parse_user_date("послезавтра") == (True, _date(2), None)
    assert parse_user_date("сегодня") == (True, _date(0), None)


def test_dash_and_slash_separators():
    raw = _date(5).replace(".", "-")
    ok, value, _ = parse_user_date(raw)
    assert ok is True
    assert value == _date(5)


@pytest.mark.parametrize("raw", ["25:00", "12:99", "7:00", "22:00", "абракадабра", "", None])
def test_bad_time_rejected(raw):
    ok, value, error = parse_user_time(raw)
    assert ok is False
    assert value is None
    assert error


@pytest.mark.parametrize("raw,expected", [("14:00", "14:00"), ("9:05", "09:05"), ("18.30", "18:30")])
def test_valid_time_accepted(raw, expected):
    ok, value, error = parse_user_time(raw)
    assert ok is True
    assert value == expected
    assert error is None


def test_time_words_accepted():
    assert parse_user_time("утро") == (True, "10:00", None)
    assert parse_user_time("вечером") == (True, "18:00", None)
