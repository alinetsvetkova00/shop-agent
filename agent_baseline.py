from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider
from pydantic_ai.usage import UsageLimits
from pydantic_ai.messages import ToolCallPart

from tools import find_orders, get_order, check_refund


# 1 - Настройки модели

MODEL_NAME = "qwen2.5:3b-instruct"
BASE_URL = "http://localhost:11434/v1"


# 2- Подключение модели

model = OpenAIChatModel(
    MODEL_NAME,
    provider=OllamaProvider(base_url=BASE_URL)
)


# 3 -Системный промпт

SYSTEM_PROMPT = """
Ты — сотрудник поддержки магазина онлайн-курсов.

Сегодня 15 декабря 2026 года.

Твои задачи:
- Находить заказы покупателей.
- Сообщать статус заказов.
- Проверять возможность возврата денег.

Правила работы:
- Отвечай на русском языке, кратко и вежливо.
- Для поиска заказов всегда запрашивай email покупателя,
  если он его ещё не сообщил.
- Используй только email, предоставленный покупателем.
- Для получения информации о заказах используй инструменты.
- Не придумывай информацию о заказах.
- Не показывай заказы других покупателей.
- Не обещай возврат до проверки его условий.
- Ты пока можешь только проверить возможность возврата.
- Не утверждай, что возврат уже оформлен.

На вопросы, не связанные с заказами и курсами, отвечай:
Напишите на support@example.com
"""


# 4- Создание агента

agent = Agent(
    model,
    system_prompt=SYSTEM_PROMPT,
    tools=[
        find_orders,
        get_order,
        check_refund
    ],
    model_settings={
        "temperature": 0,
        "max_tokens": 500
    }
)


# 5. Интерактивный чат с агентом

if __name__ == "__main__":

    history = []

    print("Агент поддержки магазина онлайн-курсов")
    print("Для завершения диалога введите exit")

    while True:

        question = input("\nВы: ").strip()

        if question.lower() == "exit":
            print("Диалог завершён")
            break

        if not question:
            continue

        result = agent.run_sync(
            question,
            message_history=history,
            usage_limits=UsageLimits(request_limit=5)
        )

        history = result.all_messages()

        print("\nАгент:", result.output)

        print("\nВызванные инструменты:")

        for message in result.new_messages():
            for part in message.parts:
                if isinstance(part, ToolCallPart):
                    print(part.tool_name)

        print("\nИспользование токенов:")
        print(result.usage())