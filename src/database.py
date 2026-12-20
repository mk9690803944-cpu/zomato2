
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "orders.db"


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def create_tables():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL,
                restaurant_name TEXT,
                order_status TEXT NOT NULL,
                payment_status TEXT NOT NULL,
                total_amount REAL,
                estimated_delivery TEXT
            )
        """)


# Automatically initialize the database when the module is imported
create_tables()


if __name__ == "__main__":
    print("SQLite database and orders table initialized successfully.")
