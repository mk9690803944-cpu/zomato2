from src.database import get_connection, create_tables

def get_order_by_id(order_id: str):
    create_tables()
    with get_connection() as conn:
        conn.row_factory = __import__("sqlite3").Row

        order = conn.execute(
            """
            SELECT * FROM orders
            WHERE order_id = ?
            """,
            (order_id,)
        ).fetchone()

    return dict(order) if order else None


def get_customer_orders(customer_id: str):
    with get_connection() as conn:
        conn.row_factory = __import__("sqlite3").Row

        orders = conn.execute(
            """
            SELECT * FROM orders
            WHERE customer_id = ?
            ORDER BY estimated_delivery DESC
            """,
            (customer_id,)
        ).fetchall()

    return [dict(order) for order in orders]