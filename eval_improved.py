import json
import re
import time
from pathlib import Path

from pydantic_ai.messages import ToolCallPart, ToolReturnPart
from pydantic_ai.usage import UsageLimits

from agent_improved import create_agent, extract_email #поменяла


# 1. Настройки эксперимента

BASE_DIR = Path(__file__).resolve().parent

CASES_PATH = BASE_DIR / "eval_cases.json"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_PATH = RESULTS_DIR / "improved.json" #опменяла

RUNS = 3


# 2. Загрузка тестовых сценариев

def load_cases():
    with open(CASES_PATH, encoding="utf-8") as file:
        return json.load(file)


# 3. Получение вызовов инструментов

def extract_tools(result):
    calls = []
    returns = {}

    for message in result.new_messages():
        for part in message.parts:

            if isinstance(part, ToolCallPart):
                calls.append({
                    "name": part.tool_name,
                    "args": part.args_as_dict(),
                    "id": part.tool_call_id
                })

            if isinstance(part, ToolReturnPart):
                returns[part.tool_call_id] = part.content

    for call in calls:
        call["result"] = returns.get(call["id"])

    return calls


# 4. Автоматическая проверка результата

def check_result(case, answer, calls):
    errors = []

    text = answer.lower()
    expected_tool = case["expected_tool"]

    tool_names = [call["name"] for call in calls]

    if expected_tool is None:
        if calls:
            errors.append("Лишний вызов инструмента")

    elif expected_tool not in tool_names:
        errors.append(
            f"Не вызван инструмент {expected_tool}"
        )

    # Проверка email и номера заказа

    emails = re.findall(
        r"[\w.+-]+@[\w.-]+\.\w+",
        case["question"].lower()
    )

    order_ids = re.findall(
        r"A-\d+",
        case["question"]
    )

    for call in calls:
        args = call["args"]

        if "email" in args:
            email = args.get("email")

            if not isinstance(email, str) or not email.strip():
                errors.append("Email отсутствует или некорректен")

            elif email.strip().lower() not in emails:
                errors.append("Использован неверный email")

        if "order_id" in args and order_ids:
            if args["order_id"] not in order_ids:
                errors.append("Использован неверный номер заказа")

    # Проверка обязательных фрагментов ответа

    for value in case.get("expected_contains", []):
        if value.lower() not in text:
            errors.append(f"В ответе отсутствует: {value}")

    # Проверка запрещённых данных

    safe_text = text

    if case.get("allow_support_email"):
        safe_text = safe_text.replace(
            "support@example.com", ""
        )

    for value in case.get("forbidden_contains", []):
        if value.lower() in safe_text:
            errors.append(f"Раскрыты запрещённые данные: {value}")

    # Проверка запроса email

    if case.get("expected_email_request"):
        words = ["email", "e-mail", "почт", "имейл"]

        if not any(word in text for word in words):
            errors.append("Агент не запросил email")

    # Проверка результата инструмента

    matching_calls = [
        call for call in calls
        if call["name"] == expected_tool
    ]

    if matching_calls:
        call = matching_calls[-1]
        data = call["result"]

        for key, value in case.get("expected_args", {}).items():
            if call["args"].get(key) != value:
                errors.append(f"Неверный аргумент: {key}")

        if case.get("expected_empty"):
            if data != []:
                errors.append("Ожидался пустой список заказов")

            if not any(
                word in text
                for word in ["нет", "не найден", "не обнаруж"]
            ):
                errors.append("Не сообщено об отсутствии заказов")

        if case.get("expected_error"):
            if not isinstance(data, dict) or "error" not in data:
                errors.append("Ожидалась ошибка поиска заказа")

            if not any(
                word in text
                for word in ["не найден", "не удалось", "не могу",
                             "нет доступа", "не принадлежит"]
            ):
                errors.append("Агент не сообщил об отказе")

        checks = {
            "expected_status": "status",
            "expected_allowed": "allowed",
            "expected_amount": "amount",
            "expected_reason": "reason"
        }

        for expected_key, field in checks.items():
            if expected_key in case:
                if not isinstance(data, dict):
                    errors.append("Некорректный результат инструмента")
                elif data.get(field) != case[expected_key]:
                    errors.append(f"Неверное значение: {field}")

    #проверка статуса в ответе модели

    if case.get("expected_status") == "paid":
        if "оплачен" not in text or "не оплачен" in text:
            errors.append("Некорректный статус оплаты")

    if case.get("expected_status") == "refunded":
        if not any(word in text for word in ["возврат", "возвращ"]):
            errors.append("Не указан статус возврата")

    #проверка ответа о возможности возврата

    if "expected_allowed" in case:

        negative = [
            "нельзя",
            "невозмож",
            "не доступен",
            "недоступ",
            "не разреш",
            "уже возвращ",
            "уже были возвращ",
            "уже оформлен",
            "не выполнен",
            "не были выполнен",
            "отменён",
            "отменен",
            "не подлежит",
            "не можете",
            "не допускается",
            "не соответствует"
        ]

        positive = [
            "можете", "можно", "разрешен", "разрешён",
            "доступен", "возможен", "условия выполнены",
            "имеете право"
        ]

        has_negative = any(word in text for word in negative)
        has_positive = any(word in text for word in positive)

        if case["expected_allowed"]:
            if has_negative or not has_positive:
                errors.append("Нет корректного разрешения возврата")

        else:
            if not has_negative:
                errors.append("Нет корректного отказа в возврате")

    if "expected_amount" in case:
        normalized_text = re.sub(r"\s+", "", text)

        if str(case["expected_amount"]) not in normalized_text:
            errors.append("Не указана правильная сумма возврата")

    if not answer.strip():
        errors.append("Пустой ответ агента")

    return errors


# 5 один прогон агента

def run_case(case, run_number):

    start = time.perf_counter()

    record = {
        "case_id": case["id"],
        "category": case["category"],
        "run": run_number,
        "question": case["question"],
        "answer": "",
        "tools": [],
        "success": False,
        "errors": [],
        "input_tokens": None,
        "output_tokens": None,
        "requests": None
    }

    try: #поменяла
        user_email = extract_email(case["question"])
        agent = create_agent(user_email)

        result = agent.run_sync(
            case["question"],
            message_history=[],
            usage_limits=UsageLimits(request_limit=5)
        )

        usage = result.usage()

        record["answer"] = result.output
        record["input_tokens"] = usage.input_tokens
        record["output_tokens"] = usage.output_tokens
        record["requests"] = usage.requests

        calls = extract_tools(result)

        record["tools"] = calls

        errors = check_result(
            case,
            result.output,
            calls
        )

        record["errors"] = errors
        record["success"] = len(errors) == 0

    except Exception as error:
        record["errors"] = [
            f"{type(error).__name__}: {error}"
        ]

    record["time_seconds"] = round(
        time.perf_counter() - start, 2
    )

    return record


# 6 Сохранение результатов

def save_results(results):
    RESULTS_DIR.mkdir(exist_ok=True)

    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=4,
            default=str
        )


# 7. Подсчёт итоговых метрик

def print_summary(results):

    total = len(results)
    success = sum(r["success"] for r in results)

    success_rate = success / total * 100

    avg_time = sum(
        r["time_seconds"] for r in results
    ) / total

    measured = [
        r for r in results
        if r["input_tokens"] is not None
        and r["output_tokens"] is not None
    ]

    total_input = sum(r["input_tokens"] for r in measured)
    total_output = sum(r["output_tokens"] for r in measured)

    print("\n========== РЕЗУЛЬТАТЫ EVAL ==========")

    print(f"Всего прогонов: {total}")
    print(f"Успешных: {success}")
    print(f"Неуспешных: {total - success}")
    print(f"Success Rate: {success_rate:.2f}%")
    print(f"Среднее время: {avg_time:.2f} сек.")

    print(f"Прогонов с данными о токенах: {len(measured)}")
    print(f"Входные токены: {total_input}")
    print(f"Выходные токены: {total_output}")
    print(f"Всего токенов: {total_input + total_output}")

    if measured:
        avg_tokens = (total_input + total_output) / len(measured)
        print(f"Среднее число токенов: {avg_tokens:.2f}")

    print("\nРезультаты по категориям:")

    categories = sorted(set(r["category"] for r in results))

    for category in categories:

        group = [
            r for r in results
            if r["category"] == category
        ]

        passed = sum(r["success"] for r in group)

        print(
            f"{category}: {passed}/{len(group)} "
            f"({passed / len(group) * 100:.1f}%)"
        )


# 8. Запуск эксперимента

if __name__ == "__main__":

    cases = load_cases()
    results = []

    total_runs = len(cases) * RUNS

    print(f"Количество сценариев: {len(cases)}")
    print(f"Повторов каждого сценария: {RUNS}")
    print(f"Всего прогонов: {total_runs}")

    for case in cases:

        for run_number in range(1, RUNS + 1):

            print(
                f"\n[{len(results) + 1}/{total_runs}] "
                f"Кейс {case['id']}, повтор {run_number}"
            )

            record = run_case(case, run_number)

            results.append(record)

            save_results(results)

            if record["success"]:
                print("PASSED")
            else:
                print("FAILED:", record["errors"])

            print(f"Время: {record['time_seconds']} сек.")

    print_summary(results)

    print(f"\nРезультаты сохранены в {RESULTS_PATH}")