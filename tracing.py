import json
import time
import uuid
from pathlib import Path

from pydantic_ai import capture_run_messages
from pydantic_ai.usage import RunUsage
from pydantic_ai.exceptions import UsageLimitExceeded


# Каждый запуск сохраняем отдельной строкой в JSONL
TRACE_PATH = Path(__file__).parent / "results" / "traces.jsonl"


def traced_run(agent, question, **kwargs):
    """Запускает агента и сохраняет историю выполнения."""

    start = time.perf_counter()
    usage = RunUsage()
    status = "error"

    with capture_run_messages() as messages:
        try:
            result = agent.run_sync(question, usage=usage, **kwargs)
            status = "ok"
            return result

        except UsageLimitExceeded:
            status = "limit"
            raise

        finally:
            # Собираем только шаги текущего запроса
            steps = []
            history = kwargs.get("message_history") or []

            for message in messages[len(history):]:
                for part in message.parts:
                    step = {"type": part.part_kind}

                    if hasattr(part, "tool_name"):
                        step["tool"] = part.tool_name

                    steps.append(step)

            # Не сохраняем email и другие данные покупателя
            trace = {
                "id": uuid.uuid4().hex,
                "status": status,
                "steps": steps,
                "requests": usage.requests,
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "time_seconds": round(time.perf_counter() - start, 3)
            }

            TRACE_PATH.parent.mkdir(exist_ok=True)

            with TRACE_PATH.open("a", encoding="utf-8") as file:
                file.write(json.dumps(trace, ensure_ascii=False) + "\n")