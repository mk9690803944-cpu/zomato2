
from src.ai_engine import get_ai_response
from src.prompts import SYSTEM_PROMPT
from src.vector_store import search_documents


def chatbot_response(user_message):
    """
    Retrieve relevant FAQs from ChromaDB
    and generate an answer using Groq.
    """

    if not user_message or not user_message.strip():
        return "Please enter your message."

    try:
        # Step 1: Search relevant FAQs
        results = search_documents(user_message, top_k=3)

        documents = results.get("documents", [[]])[0]

        # Step 2: Prepare retrieved context
        if documents:
            context = "\n\n".join(documents)
        else:
            context = "No relevant FAQ information was found."

        # Step 3: Build prompt for Groq
        prompt = f"""
{SYSTEM_PROMPT}

RETRIEVED KNOWLEDGE BASE INFORMATION:
{context}

CUSTOMER MESSAGE:
{user_message}

INSTRUCTIONS:
- Use the retrieved information to answer the customer.
- Do not invent order status, refund eligibility, or company policies.
- If the retrieved information does not answer the question,
  politely explain that you need more information or support verification.
- Do not claim that an order was cancelled, refunded, or modified.
- Respond in a polite and helpful customer support tone.
- Never claim you can check live order status or delivery time.
- Explain that order verification requires access to the order system.
"""

        # Step 4: Generate AI response
        response = get_ai_response(prompt)

        if response is None:
            return "Sorry, something went wrong. Please try again."

        return response

    except Exception as e:
        print(f"Chatbot error: {e}")
        return "Sorry, I could not process your request. Please try again."
