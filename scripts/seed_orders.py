import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.database import create_tables, get_connection
from data.sample_orders import SAMPLE_ORDERS


def seed_orders():
    create_tables()

    with get_connection() as conn:
        for order in SAMPLE_ORDERS:
            conn.execute("""
                INSERT OR REPLACE INTO orders (
                    order_id,
                    customer_id,
                    restaurant_name,
                    order_status,
                    payment_status,
                    total_amount,
                    estimated_delivery
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                order["order_id"],
                order["customer_id"],
                order["restaurant_name"],
                order["order_status"],
                order["payment_status"],
                order["total_amount"],
                order["estimated_delivery"]
            ))

    print(f"Successfully inserted {len(SAMPLE_ORDERS)} sample orders.")


if __name__ == "__main__":
    seed_orders()