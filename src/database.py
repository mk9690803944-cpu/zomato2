
import sqlite3
from pathlib import Path

from data.sample_orders import SAMPLE_ORDERS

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

        # Insert demo orders without overwriting existing records
        conn.executemany("""
            INSERT OR IGNORE INTO orders (
                order_id,
                customer_id,
                restaurant_name,
                order_status,
                payment_status,
                total_amount,
                estimated_delivery
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, [
            (
                order["order_id"],
                order["customer_id"],
                order["restaurant_name"],
                order["order_status"],
                order["payment_status"],
                order["total_amount"],
                order["estimated_delivery"]
            )
            for order in SAMPLE_ORDERS
        ])


# Initialize database automatically
create_tables()


if __name__ == "__main__":
    print("Database initialized successfully.")

    with get_connection() as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM orders"
        ).fetchone()

        print("Total orders:", count)
