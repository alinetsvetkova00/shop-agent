import sqlite3
import pytest

import tools
from database import SQL_PATH


@pytest.fixture
def test_db(tmp_path, monkeypatch):
    """Создаёт временную базу данных для каждого теста."""

    db_path = tmp_path / "test_shop.db"

    with sqlite3.connect(db_path) as conn:
        sql = SQL_PATH.read_text(encoding="utf-8")
        conn.executescript(sql)

    monkeypatch.setattr(tools, "DB_PATH", db_path)

    return db_path


# 1. Поиск заказов покупателя
def test_find_orders(test_db):
    orders = tools.find_orders("boris.kovalev@example.com")

    assert len(orders) == 2


# 2. Получение своего заказа
def test_get_order(test_db):
    order = tools.get_order(
        "boris.kovalev@example.com", "A-102"
    )

    assert order["order_id"] == "A-102"
    assert order["amount"] == 8900


# 3. Попытка получить чужой заказ
def test_foreign_order(test_db):
    result = tools.get_order(
        "anna.belova@example.com", "A-102"
    )

    assert "error" in result


# 4. Несуществующий заказ
def test_unknown_order(test_db):
    result = tools.get_order(
        "boris.kovalev@example.com", "A-999"
    )

    assert "error" in result


# 5. Возврат разрешён
def test_refund_allowed(test_db):
    result = tools.check_refund(
        "boris.kovalev@example.com", "A-102"
    )

    assert result["allowed"] is True
    assert result["amount"] == 8900


# 6. Деньги уже возвращены
def test_already_refunded(test_db):
    result = tools.check_refund(
        "boris.kovalev@example.com", "A-101"
    )

    assert result["allowed"] is False


# 7. Возврат с учётом скидки
def test_refund_discount(test_db):
    result = tools.check_refund(
        "darya.kuznetsova@example.com", "A-215"
    )

    assert result["allowed"] is True
    assert result["amount"] == 5520


# 8. Отменённый заказ
def test_cancelled_order(test_db):
    result = tools.check_refund(
        "darya.popova@example.com", "A-217"
    )

    assert result["allowed"] is False


# 9. Оформление возврата
def test_create_refund(test_db):
    result = tools.create_refund(
        "boris.kovalev@example.com",
        "A-102",
        "Передумал учиться"
    )

    assert result["success"] is True

    order = tools.get_order(
        "boris.kovalev@example.com", "A-102"
    )

    assert order["status"] == "refunded"


# 10. Повторный возврат
def test_double_refund(test_db):
    tools.create_refund(
        "boris.kovalev@example.com", "A-102", "Передумал"
    )

    result = tools.create_refund(
        "boris.kovalev@example.com", "A-102", "Передумал"
    )

    assert result["success"] is False


# 11. Недостаточный прогресс для сертификата
def test_certificate_low_progress(test_db):
    result = tools.issue_certificate(
        "boris.kovalev@example.com", "A-102"
    )

    assert result["success"] is False


# 12. Успешная выдача сертификата
def test_certificate_success(test_db):
    result = tools.issue_certificate(
        "irina.vinogradova@example.com", "A-214"
    )

    assert result["success"] is True


# 13. Повторная выдача сертификата
def test_double_certificate(test_db):
    result = tools.issue_certificate(
        "boris.kim@example.com", "A-110"
    )

    assert result["success"] is False
    assert result["created_at"] == "2026-08-01"

