import re
import sqlite3

from pathlib import Path


# 1. Пути к документам

BASE_DIR = Path(__file__).resolve().parent

DOCUMENTS = [
    BASE_DIR / "shop" / "courses.md",
    BASE_DIR / "shop" / "rules.md"
]


# 2. Разбиение документов на фрагменты

def split_document(path: Path) -> list[dict]:
    """Разбивает Markdown-документ по заголовкам."""

    text = path.read_text(encoding="utf-8")

    sections = re.split(r"(?m)^## ", text)

    chunks = []

    for section in sections:

        section = section.strip()

        if not section:
            continue

        lines = section.splitlines()

        title = lines[0].lstrip("# ").strip()

        content = "\n".join(lines[1:]).strip()

        if not content:
            continue

        chunks.append({
            "source": path.name,
            "title": title,
            "content": content
        })

    return chunks


# 3. Создание поискового индекса

def build_index():
    """Создаёт полнотекстовый индекс SQLite FTS5."""

    conn = sqlite3.connect(":memory:")

    conn.row_factory = sqlite3.Row

    conn.execute("""
        CREATE VIRTUAL TABLE documents
        USING fts5(
            source UNINDEXED,
            title,
            content,
            tokenize='unicode61'
        )
    """)

    for path in DOCUMENTS:

        chunks = split_document(path)

        for chunk in chunks:

            conn.execute("""
                INSERT INTO documents
                    (source, title, content)
                VALUES (?, ?, ?)
            """, (
                chunk["source"],
                chunk["title"],
                chunk["content"]
            ))

    conn.commit()

    return conn


# 4. Создание индекса при загрузке модуля

INDEX = build_index()


# 5. Подготовка поискового запроса

def prepare_query(query: str) -> str:
    """Выделяет ключевые слова для поиска."""

    stop_words = {
        "как", "какой", "какая", "какие",
        "сколько", "кто", "что", "где",
        "когда", "для", "или", "это",
        "мне", "меня", "есть", "можно",
        "ли", "мой", "моя", "мои",
        "расскажи", "подскажи", "про",
        "курс", "курса", "курсе", "курсы",
        "курсов", "нужно", "при", "его"
    }

    words = re.findall(r"\w+", query.lower())

    keywords = []

    for word in words:

        if word in stop_words:
            continue

        if len(word) < 2:
            continue

        # Упрощённый поиск по началу слова
        if len(word) >= 6 and word.isalpha():
            word = word[:-2]

        keywords.append(f'"{word}"*')

    keywords = list(dict.fromkeys(keywords))

    return " OR ".join(keywords)


# 6. Поиск документов

def search_documents(query: str) -> list[dict]:
    """
    Ищет информацию по описаниям курсов и правилам магазина.
    Используй для вопросов о преподавателях, стоимости,
    программе курсов, датах, нагрузке, возвратах
    и условиях выдачи сертификатов.
    """

    search_query = prepare_query(query)

    if not search_query:
        return []

    rows = INDEX.execute("""
        SELECT
            source,
            title,
            content,
            bm25(documents, 0.0, 5.0, 1.0) AS score
        FROM documents
        WHERE documents MATCH ?
        ORDER BY score
        LIMIT 3
    """, (search_query,)).fetchall()

    return [
        {
            "source": row["source"],
            "title": row["title"],
            "content": row["content"]
        }
        for row in rows
    ]


# 7. Ручная проверка поиска

if __name__ == "__main__":

    count = INDEX.execute("""
        SELECT COUNT(*) FROM documents
    """).fetchone()[0]

    print(f"Количество фрагментов: {count}")

    questions = [
        "SQL с нуля",
        "Разработка ИИ-агентов",
        "Условия возврата денег",
        "Как получить сертификат?",
        "Docker и Kubernetes"
    ]

    for question in questions:

        print(f"\nВопрос: {question}")

        results = search_documents(question)

        for result in results:

            print(
                f"Источник: {result['source']} | "
                f"Раздел: {result['title']}"
            )
            