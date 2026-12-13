
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing. Check your .env file.")

client = Groq(api_key=api_key)

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


def get_ai_response(prompt):
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful Zomato customer support assistant. "
                        "Help customers with food orders, delivery, refunds, "
                        "payments, cancellations and restaurant queries. "
                        "Be polite, concise and professional. "
                        "Never invent order details or claim an action "
                        "has been completed when it has not."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.5,
            max_tokens=500
        )

        return response.choices[0].message.content

    except Exception as e:
        print(f"Unable to generate response: {e}")
        return "Sorry, I'm unable to process your request right now."
