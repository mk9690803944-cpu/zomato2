from src.ai_engine import get_ai_response
from src.prompts import SYSTEM_PROMPT
from src.support_service import get_support_context


def chatbot_response(user_message, order_id=None):

    if not user_message or not user_message.strip():
        return "Please enter your message."

    try:
        # Retrieve order information and relevant FAQs
        context = get_support_context(
            query=user_message,
            order_id=order_id
        )
        if order_id and "No order found with this order ID." in context:
         return (
        f"Sorry, order {order_id} could not be found "
        "in our demo database. Please verify your order ID."
    )

        prompt = f"""
{SYSTEM_PROMPT}

CUSTOMER SUPPORT CONTEXT:
{context}

CUSTOMER MESSAGE:
{user_message}

INSTRUCTIONS:
- Use the provided order information and FAQs.
- Answer using retrieved information only.
- You may report the retrieved demo order status.
- Never invent order details, refunds, or company policies.
- Do not claim that an order was cancelled, refunded, or modified.
- If an order is not found, explain that it could not be located.
- If information is insufficient, ask for clarification.
- Never claim to access a live Zomato system.
- Be polite, clear, and helpful.
- Never ask customers for phone numbers, email addresses, passwords, or OTPs.
- If the order ID is not found, clearly say the order could not be located.
- Never promise to verify an order using personal information.
- Never claim access to live Zomato systems.
- Never invent app features such as live maps, live location,
  or delivery-person tracking.
- Do not add information that is not present in the retrieved FAQs
  or customer order data.
- If information is unavailable, clearly say so.
- Never invent refund processing timelines.
- Never invent support email addresses, phone numbers, or contact links.
- Never request a customer's personal phone number or email.
- Only explain refund policies explicitly provided in the retrieved FAQs.
- If refund information is unavailable, clearly say that support verification is required.

"""

        response = get_ai_response(prompt)

        if response is None:
            return "Sorry, something went wrong. Please try again."

        return response

    except Exception as e:
        import traceback
        print("CHATBOT ERROR:", repr(e))
        traceback.print_exc()
        return f"Chatbot error: {type(e).__name__}: {e}"