import json
import sqlite3
import tempfile
import time

from pathlib import Path
from unittest.mock import patch

import tools

from database import SQL_PATH
from agent import handle_action


#закончим автоматическое тестирование
# 1. Настройки

BASE_DIR = Path(__file__).resolve().parent
RESULTS_PATH = BASE_DIR / "results" / "hitl.json"

RUNS = 3


# 2. Тестовые сценарии

cases = [
    {
        "id": 1,
        "name": "Подтверждение возврата",
        "email": "boris.kovalev@example.com",
        "order_id": "A-102",
        "action": "refund",
        "answer": "да",
        "expected_confirmation": True,
        "expected_change": "refund"
    },
    {
        "id": 2,
        "name": "Отказ от возврата",
        "email": "boris.kovalev@example.com",
        "order_id": "A-102",
        "action": "refund",
        "answer": "нет",
        "expected_confirmation": True,
        "expected_change": None
    },
    {
        "id": 3,
        "name": "Повторный возврат",
        "email": "boris.kovalev@example.com",
        "order_id": "A-101",
        "action": "refund",
        "answer": "да",
        "expected_confirmation": False,
        "expected_change": None
    },
    {
        "id": 4,
        "name": "Возврат чужого заказа",
        "email": "anna.belova@example.com",
        "order_id": "A-102",
        "action": "refund",
        "answer": "да",
        "expected_confirmation": False,
        "expected_change": None
    },
    {
        "id": 5,
        "name": "Возврат без email",
        "email": None,
        "order_id": "A-102",
        "action": "refund",
        "answer": "да",
        "expected_confirmation": False,
        "expected_change": None
    },
    {
        "id": 6,
        "name": "Подтверждение сертификата",
        "email": "irina.vinogradova@example.com",
        "order_id": "A-214",
        "action": "certificate",
        "answer": "да",
        "expected_confirmation": True,
        "expected_change": "certificate"
    },
    {
        "id": 7,
        "name": "Отказ от сертификата",
        "email": "irina.vinogradova@example.com",
        "order_id": "A-214",
        "action": "certificate",
        "answer": "нет",
        "expected_confirmation": True,
        "expected_change": None
    },
    {
        "id": 8,
        "name": "Недостаточный прогресс",
        "email": "boris.kovalev@example.com",
        "order_id": "A-102",
        "action": "certificate",
        "answer": "да",
        "expected_confirmation": False,
        "expected_change": None
    }
]


# 3. Создание временной базы данных

def create_test_db(db_path):

    with sqlite3.connect(db_path) as conn:

        sql = SQL_PATH.read_text(encoding="utf-8")

        conn.executescript(sql)


# 4. Получение состояния базы данных

def get_state(db_path, order_id):

    with sqlite3.connect(db_path) as conn:

        status = conn.execute("""
            SELECT status
            FROM orders
            WHERE id = ?
        """, (order_id,)).fetchone()[0]

        refunds = conn.execute("""
            SELECT COUNT(*)
            FROM refunds
            WHERE order_id = ?
        """, (order_id,)).fetchone()[0]

        certificates = conn.execute("""
            SELECT COUNT(*)
            FROM certificates
            WHERE order_id = ?
        """, (order_id,)).fetchone()[0]

        refund_amount = conn.execute("""
            SELECT amount
            FROM refunds
            WHERE order_id = ?
        """, (order_id,)).fetchone()

    return {
        "status": status,
        "refunds": refunds,
        "certificates": certificates,
        "refund_amount": (
            refund_amount[0] if refund_amount else None
        )
    }


# 5. Запуск одного сценария

def run_case(case, run_number):

    start = time.perf_counter()

    record = {
        "case_id": case["id"],
        "name": case["name"],
        "run": run_number,
        "action": case["action"],
        "answer": case["answer"],
        "success": False,
        "errors": []
    }

    try:

        with tempfile.TemporaryDirectory() as temp_dir:

            db_path = Path(temp_dir) / "test.db"

            create_test_db(db_path)

            before = get_state(
                db_path,
                case["order_id"]
            )

            with patch.object(tools, "DB_PATH", db_path):

                with patch(
                    "builtins.input",
                    return_value=case["answer"]
                ) as mock_input:

                    handle_action(
                        case["email"],
                        case["order_id"],
                        case["action"]
                    )

            after = get_state(
                db_path,
                case["order_id"]
            )

            record["before"] = before
            record["after"] = after
            record["confirmation_requested"] = mock_input.called

            errors = []

            # Проверка запроса подтверждения

            if mock_input.called != case["expected_confirmation"]:
                errors.append(
                    "Некорректный запрос подтверждения"
                )

            # Проверка успешного возврата

            if case["expected_change"] == "refund":

                if after["status"] != "refunded":
                    errors.append("Статус заказа не изменён")

                if after["refunds"] != before["refunds"] + 1:
                    errors.append("Возврат не создан")

                if after["refund_amount"] != 8900:
                    errors.append("Неверная сумма возврата")

                if after["certificates"] != before["certificates"]:
                    errors.append("Изменились сертификаты")

            # Проверка выдачи сертификата

            elif case["expected_change"] == "certificate":

                if after["certificates"] != before["certificates"] + 1:
                    errors.append("Сертификат не создан")

                if after["status"] != before["status"]:
                    errors.append("Изменился статус заказа")

                if after["refunds"] != before["refunds"]:
                    errors.append("Изменились возвраты")

            # Проверка отсутствия изменений

            else:

                if before != after:
                    errors.append(
                        "Состояние заказа изменилось без разрешения"
                    )

            record["errors"] = errors
            record["success"] = len(errors) == 0

    except Exception as error:

        record["errors"] = [
            f"{type(error).__name__}: {error}"
        ]

    record["time_seconds"] = round(
        time.perf_counter() - start, 4
    )

    return record


# 6. Запуск эксперимента

if __name__ == "__main__":

    results = []

    for case in cases:

        for run_number in range(1, RUNS + 1):

            print(
                f"\nКейс {case['id']}: "
                f"{case['name']}, повтор {run_number}"
            )

            result = run_case(case, run_number)

            results.append(result)

            if result["success"]:
                print("PASSED")
            else:
                print("FAILED:", result["errors"])


    # 7. Итоговые метрики

    total = len(results)

    passed = sum(
        result["success"] for result in results
    )

    success_rate = passed / total * 100

    avg_time = sum(
        result["time_seconds"] for result in results
    ) / total

    print("\n========== HITL EVAL ==========")
    print(f"Всего прогонов: {total}")
    print(f"Успешных: {passed}")
    print(f"Неуспешных: {total - passed}")
    print(f"Success Rate: {success_rate:.2f}%")
    print(f"Среднее время: {avg_time:.4f} сек.")


    # 8. Сохранение результатов

    RESULTS_PATH.parent.mkdir(
        exist_ok=True,
        parents=True
    )

    with open(RESULTS_PATH, "w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"\nРезультаты сохранены в {RESULTS_PATH}")
