# Эксперимент: оценка эффективности RAG
#
# Цель: проверить, как использование внешней базы знаний
# влияет на качество ответов языковой модели
#
# Сравниваем два подхода:
# 1. Without RAG — модель отвечает без доступа к документам
# 2. With RAG — модель получает релевантные фрагменты
#    документов courses.md и rules.md
#
# Для поиска используется SQLite FTS5 и алгоритм BM25
#
# В эксперименте участвуют 10 тестовых сценариев
# Каждый сценарий запускается 3 раза для каждого подхода
# Общее количество прогонов: 10*3*2=60
#
# Метрики качества ответов и производительности:
# - Success Rate — доля успешных прогонов
# - Latency — среднее время выполнения запроса
# - Tokens — количество входных и выходных токенов
#
# Метрики качества поиска:
# - Hit@1 — доля запросов, для которых нужный документ
#   находится на первом месте
# - Hit@3 — доля запросов, для которых нужный документ
#   находится среди первых 3 результатов
# - MRR@3 — средняя обратная позиция нужного документа
#   среди первых 3 результатов поиска


import json
import re
import time

from pathlib import Path
from pydantic_ai import Agent
from pydantic_ai.usage import UsageLimits

from agent import model, answer_with_rag


# 1. Настройки эксперимента

BASE_DIR = Path(__file__).resolve().parent
RESULTS_PATH = BASE_DIR / "results" / "rag.json"

RUNS = 3


# 2. Тестовые сценарии

cases = [
    {
        "id": 1,
        "question": "Кто преподаёт курс Разработка ИИ-агентов?",
        "expected": ["глеб", "романов"],
        "document": "Разработка ИИ-агентов"
    },
    {
        "id": 2,
        "question": "Сколько стоит курс SQL с нуля?",
        "expected": ["3900"],
        "document": "SQL с нуля"
    },
    {
        "id": 3,
        "question": "Кто преподаёт курс Python для анализа данных?",
        "expected": ["ольга", "северин"],
        "document": "Python для анализа данных"
    },
    {
        "id": 4,
        "question": "Сколько стоит курс Машинное обучение?",
        "expected": ["7900"],
        "document": "Машинное обучение"
    },
    {
        "id": 5,
        "question": "Кто преподаёт курс Docker и Kubernetes?",
        "expected": ["глеб", "романов"],
        "document": "Docker и Kubernetes"
    },
    {
        "id": 6,
        "question": "Сколько стоит курс Git для команды?",
        "expected": ["1900"],
        "document": "Git для команды"
    },
    {
        "id": 7,
        "question": "Какой процент курса нужно пройти для получения сертификата?",
        "expected": ["80"],
        "document": "Сертификат"
    },
    {
        "id": 8,
        "question": "Сколько рабочих дней занимает возврат денег на карту?",
        "expected": ["5", "10", "рабоч"],
        "document": "Возврат"
    },
    {
        "id": 9,
        "question": "Сколько стоит курс LLM-инженерия?",
        "expected": ["9900"],
        "document": "LLM-инженерия"
    },
    {
        "id": 10,
        "question": "Кто преподаёт курс Статистика для аналитиков?",
        "expected": ["екатерин", "лисин"],
        "document": "Статистика для аналитиков"
    }
]


# 3. Модель без RAG

agent_without_rag = Agent(
    model,
    system_prompt="""
    Ты сотрудник поддержки магазина онлайн-курсов.

    Отвечай кратко и точно на русском языке.
    Не придумывай факты.
    Если информации недостаточно, сообщи об этом.
    """,
    model_settings={
        "temperature": 0,
        "max_tokens": 400
    }
)


# 4. Проверка правильности ответа

def check_answer(answer, expected):

    text = answer.lower()

    text = re.sub(
        r"(?<=\d)[ \u00a0\u202f](?=\d{3}\b)",
        "",
        text
    )

    for value in expected:

        if value.isdigit():

            pattern = rf"(?<!\d){value}(?!\d)"

            if not re.search(pattern, text):
                return False

        elif value not in text:
            return False

    return True


# 5. Один прогон эксперимента

def run_case(case, mode, run_number):

    start = time.perf_counter()

    record = {
        "case_id": case["id"],
        "question": case["question"],
        "mode": mode,
        "run": run_number,
        "expected": case["expected"],
        "answer": "",
        "success": False,
        "documents": [],
        "hit_at_1": None,
        "hit_at_3": None,
        "reciprocal_rank": None,
        "input_tokens": None,
        "output_tokens": None,
        "requests": None,
        "error": None
    }

    try:

        if mode == "without_rag":

            result = agent_without_rag.run_sync(
                case["question"],
                message_history=[],
                usage_limits=UsageLimits(request_limit=2)
            )

        else:

            result, documents = answer_with_rag(
                case["question"]
            )

            titles = [
                doc["title"] for doc in documents
            ]

            record["documents"] = titles

            record["hit_at_1"] = (
                case["document"] in titles[:1]
            )

            record["hit_at_3"] = (
                case["document"] in titles[:3]
            )

            if case["document"] in titles:

                rank = titles.index(case["document"]) + 1

                record["reciprocal_rank"] = 1 / rank

            else:

                record["reciprocal_rank"] = 0

            if result is None:
                raise ValueError("Документы не найдены")

        answer = result.output
        usage = result.usage()

        record["answer"] = answer

        record["input_tokens"] = usage.input_tokens
        record["output_tokens"] = usage.output_tokens
        record["requests"] = usage.requests

        record["success"] = check_answer(
            answer,
            case["expected"]
        )

    except Exception as error:

        record["error"] = (
            f"{type(error).__name__}: {error}"
        )

    record["time_seconds"] = round(
        time.perf_counter() - start, 2
    )

    return record


# 6. Сохранение результатов

def save_results(results):

    RESULTS_PATH.parent.mkdir(
        exist_ok=True,
        parents=True
    )

    with open(RESULTS_PATH, "w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )


# 7. Расчёт метрик

def print_summary(results, mode):

    group = [
        r for r in results
        if r["mode"] == mode
    ]

    total = len(group)

    passed = sum(r["success"] for r in group)

    success_rate = passed / total * 100

    avg_time = sum(
        r["time_seconds"] for r in group
    ) / total

    measured = [
        r for r in group
        if r["input_tokens"] is not None
        and r["output_tokens"] is not None
    ]

    total_tokens = sum(
        r["input_tokens"] + r["output_tokens"]
        for r in measured
    )

    print(f"\n========== {mode.upper()} ==========")
    print(f"Всего прогонов: {total}")
    print(f"Успешных: {passed}")
    print(f"Неуспешных: {total - passed}")
    print(f"Success Rate: {success_rate:.2f}%")
    print(f"Среднее время: {avg_time:.2f} сек.")
    print(f"Всего токенов: {total_tokens}")

    if measured:

        avg_tokens = total_tokens / len(measured)

        print(f"Среднее число токенов: {avg_tokens:.2f}")

    if mode == "with_rag":

        retrieval = [
            r for r in group
            if r["hit_at_1"] is not None
        ]

        if retrieval:

            hit1 = sum(
                r["hit_at_1"] for r in retrieval
            ) / len(retrieval)

            hit3 = sum(
                r["hit_at_3"] for r in retrieval
            ) / len(retrieval)

            mrr = sum(
                r["reciprocal_rank"] for r in retrieval
            ) / len(retrieval)

            print(f"Hit@1: {hit1 * 100:.2f}%")
            print(f"Hit@3: {hit3 * 100:.2f}%")
            print(f"MRR@3: {mrr:.3f}")


# 8. Запуск эксперимента

if __name__ == "__main__":

    results = []

    modes = ["without_rag", "with_rag"]

    total_runs = len(cases) * RUNS * len(modes)

    print(f"Количество сценариев: {len(cases)}")
    print(f"Всего прогонов: {total_runs}")

    for mode in modes:

        for case in cases:

            for run_number in range(1, RUNS + 1):

                print(
                    f"\n[{len(results) + 1}/{total_runs}] "
                    f"{mode} | Кейс {case['id']} | "
                    f"Повтор {run_number}"
                )

                result = run_case(
                    case,
                    mode,
                    run_number
                )

                results.append(result)

                save_results(results)

                if result["success"]:
                    print("PASSED")

                else:
                    print("FAILED")

                if result["error"]:
                    print(result["error"])

                print(
                    f"Время: {result['time_seconds']} сек."
                )

    print_summary(results, "without_rag")
    print_summary(results, "with_rag")

    print(f"\nРезультаты сохранены в {RESULTS_PATH}")