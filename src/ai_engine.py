import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()


def get_config(name, default=None):
    value = os.getenv(name)

    if value:
        return value

    try:
        import streamlit as st
        return st.secrets.get(name, default)
    except Exception:
        return default


api_key = get_config("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing. Check Streamlit Secrets.")

client = Groq(api_key=api_key)

MODEL = get_config("GROQ_MODEL", "openai/gpt-oss-20b")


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
                {"role": "user", "content": prompt}
            ],
            temperature=0.5,
            max_tokens=500
        )

        return response.choices[0].message.content

    except Exception as e:
        print(f"Unable to generate response: {e}")
        return "Sorry, I'm unable to process your request right now."