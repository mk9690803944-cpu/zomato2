from src.order_service import get_order_by_id, get_customer_orders


def test_get_order_by_id():
    order = get_order_by_id("ZOM1001")

    assert order is not None
    assert order["order_id"] == "ZOM1001"
    assert order["customer_id"] == "CUST001"


def test_get_nonexistent_order():
    order = get_order_by_id("INVALID999")

    assert order is None


def test_get_customer_orders():
    orders = get_customer_orders("CUST001")

    assert len(orders) == 2
    assert all(order["customer_id"] == "CUST001" for order in orders)