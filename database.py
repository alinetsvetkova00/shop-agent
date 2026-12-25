import sqlite3
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "shop" / "shop.db"
SQL_PATH = BASE_DIR / "shop" / "shop.sql"


def init_db():
    """Создаёт базу данных из SQL-файла."""

    if DB_PATH.exists():
        print("База данных уже существует")
        return

    with sqlite3.connect(DB_PATH) as conn:
        sql = SQL_PATH.read_text(encoding="utf-8")
        conn.executescript(sql)

    print("База данных успешно создана")


if __name__ == "__main__":
    init_db()