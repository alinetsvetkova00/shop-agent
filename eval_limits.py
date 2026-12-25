import json
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.usage import UsageLimits
from pydantic_ai.exceptions import UsageLimitExceeded

from tracing import traced_run, TRACE_PATH


RESULTS_PATH = Path(__file__).parent / "results" / "limits.json"


# Имитируем модель, которая постоянно повторяет один запрос
def looping_model(messages, info):
    return ModelResponse(
        parts=[
            ToolCallPart(
                tool_name="get_order",
                args={"order_id": "A-999"}
            )
        ]
    )


# Несуществующий заказ
def get_order(order_id: str) -> dict:
    return {"error": "Заказ не найден"}


def run_case(limit, run):

    agent = Agent(
        FunctionModel(looping_model),
        tools=[get_order]
    )

    stopped = False

    try:
        traced_run(
            agent,
            "Найди заказ A-999",
            usage_limits=UsageLimits(request_limit=limit)
        )

    except UsageLimitExceeded:
        stopped = True

    # Проверяем последнюю запись в логах
    with TRACE_PATH.open(encoding="utf-8") as file:
        trace = json.loads(file.readlines()[-1])

    tool_calls = [
        step for step in trace["steps"]
        if step["type"] == "tool-call"
    ]

    # Агент должен остановиться на заданном лимите
    success = (
        stopped
        and trace["status"] == "limit"
        and trace["requests"] == limit
        and len(tool_calls) == limit
    )

    return {
        "run": run,
        "request_limit": limit,
        "requests": trace["requests"],
        "tool_calls": len(tool_calls),
        "status": trace["status"],
        "time_seconds": trace["time_seconds"],
        "trace_id": trace["id"],
        "success": success
    }


if __name__ == "__main__":

    results = []

    # Проверяем два разных лимита по три раза
    for limit in [2, 5]:
        for run in range(1, 4):

            result = run_case(limit, run)
            results.append(result)

            print(
                f"Лимит: {limit}, "
                f"прогон: {run}, "
                f"запросов: {result['requests']}, "
                f"статус: {result['status']}, "
                f"успех: {result['success']}"
            )

    passed = sum(result["success"] for result in results)

    print("\nРезультаты проверки лимитов")
    print(f"Всего прогонов: {len(results)}")
    print(f"Успешных: {passed}")
    print(f"Неуспешных: {len(results) - passed}")
    print(f"Success Rate: {passed / len(results):.2%}")

    with RESULTS_PATH.open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=4)

    print(f"\nРезультаты сохранены в {RESULTS_PATH}")