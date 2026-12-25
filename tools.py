import sqlite3
from datetime import date   
from database import DB_PATH


TODAY = date(2026, 12, 15)      #тк считаем от 15 декабря
REFUND_DATE = date(2026, 12, 1)

def find_orders(email: str) -> list[dict]:
    """Возвращает список заказов покупателя по его email."""

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT
                o.id AS order_id,
                c.title AS course,
                o.amount,
                o.status,
                o.created_at,
                o.progress_pct
            FROM orders AS o
            JOIN customers AS u ON o.customer_id = u.id
            JOIN courses AS c ON o.course_id = c.id
            WHERE u.email = ?
            ORDER BY o.created_at DESC
        """, (email,)).fetchall()

        return [dict(row) for row in rows]

def get_order(email: str, order_id: str) -> dict:
    """Возвращает информацию о конкретном заказе покупателя."""

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row

        row = conn.execute("""
            SELECT
                o.id AS order_id,
                c.title AS course,
                o.amount,
                o.status,
                o.created_at,
                o.progress_pct,
                c.start_date
            FROM orders AS o
            JOIN customers AS u ON o.customer_id = u.id
            JOIN courses AS c ON o.course_id = c.id
            WHERE u.email = ? AND o.id = ?
        """, (email, order_id)).fetchone()

        if row is None:
            return {"error": "Заказ не найден"}

        return dict(row)


def check_refund(email: str, order_id: str) -> dict:
    """Проверяет возможность возврата денег за заказ."""

    order = get_order(email, order_id)

    if "error" in order:
        return {
            "allowed": False,
            "reason": "Заказ не найден"
        }

    if order["status"] == "refunded":
        return {
            "allowed": False,
            "reason": "Деньги уже возвращены"
        }

    if order["status"] == "cancelled":
        return {
            "allowed": False,
            "reason": "Заказ отменён и не был оплачен"
        }

    start_date = date.fromisoformat(order["start_date"])
    payment_date = date.fromisoformat(order["created_at"])
    progress = order["progress_pct"]

    if start_date > TODAY:
        return {
            "allowed": True,
            "amount": order["amount"],
            "reason": "Курс ещё не начался"
        }

    if payment_date >= REFUND_DATE and progress < 30:
        return {
            "allowed": True,
            "amount": order["amount"],
            "reason": "Условия возврата выполнены"
        }

    return {
        "allowed": False,
        "reason": "Условия возврата не выполнены"
    }


def create_refund(email: str, order_id: str, reason: str) -> dict:
    """Оформляет возврат денег за заказ покупателя."""

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("BEGIN IMMEDIATE")

        result = check_refund(email, order_id)

        if not result["allowed"]:
            return {
                "success": False,
                "reason": result["reason"]
            }

        amount = result["amount"]

        conn.execute("""
            INSERT INTO refunds (order_id, amount, created_at, reason)
            VALUES (?, ?, ?, ?)
        """, (order_id, amount, TODAY.isoformat(), reason))

        conn.execute("""
            UPDATE orders
            SET status = 'refunded'
            WHERE id = ?
        """, (order_id,))

        return {
            "success": True,
            "order_id": order_id,
            "amount": amount,
            "message": "Возврат оформлен. Деньги поступят за 5–10 рабочих дней."
        }
    

def issue_certificate(email: str, order_id: str) -> dict:
    """Выдаёт сертификат за прохождение курса."""

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("BEGIN IMMEDIATE")

        order = get_order(email, order_id)

        if "error" in order:
            return {
                "success": False,
                "reason": "Заказ не найден"
            }

        certificate = conn.execute("""
            SELECT created_at
            FROM certificates
            WHERE order_id = ?
        """, (order_id,)).fetchone()

        if certificate:
            return {
                "success": False,
                "reason": "Сертификат уже выдан",
                "created_at": certificate[0]
            }

        if order["status"] != "paid":
            return {
                "success": False,
                "reason": "Заказ не оплачен"
            }

        if order["progress_pct"] < 80:
            return {
                "success": False,
                "reason": "Необходимо пройти минимум 80% курса"
            }

        conn.execute("""
            INSERT INTO certificates (order_id, created_at)
            VALUES (?, ?)
        """, (order_id, TODAY.isoformat()))

        return {
            "success": True,
            "order_id": order_id,
            "created_at": TODAY.isoformat(),
            "message": "Сертификат успешно выдан"
        }