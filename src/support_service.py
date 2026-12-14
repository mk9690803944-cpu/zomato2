from src.order_service import get_order_by_id
from src.vector_store import search_documents


def get_support_context(query: str, order_id: str = None):
    context = []

    # Retrieve order information from SQLite
    if order_id:
        order = get_order_by_id(order_id)

        if order:
            context.append(
                "CUSTOMER ORDER INFORMATION:\n"
                f"Order ID: {order['order_id']}\n"
                f"Restaurant: {order['restaurant_name']}\n"
                f"Order Status: {order['order_status']}\n"
                f"Payment Status: {order['payment_status']}\n"
                f"Total Amount: ₹{order['total_amount']}\n"
                f"Estimated Delivery: {order['estimated_delivery']}"
            )
        else:
            context.append("No order found with this order ID.")

    # Retrieve relevant FAQs from ChromaDB
    results = search_documents(query, top_k=3, threshold=0.75)
    faqs = results["documents"][0]

    if faqs:
        context.append(
            "RELEVANT SUPPORT FAQs:\n" + "\n\n".join(faqs)
        )
    else:
        context.append("No relevant FAQ found.")

    return "\n\n".join(context)