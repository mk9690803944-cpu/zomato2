import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from src.chatbot import chatbot_response

# Page configuration
st.set_page_config(
    page_title="Zomato2 AI Support",
    page_icon="🍔",
    layout="centered"
)

# Application heading
st.title("🍔 Zomato2 AI Customer Support")
st.caption("Your AI assistant for food delivery and restaurant queries.")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar
with st.sidebar:
    st.header("Customer Support")
    st.write("Ask us about:")
    st.write("- Order delays")
    st.write("- Refunds")
    st.write("- Cancellations")
    st.write("- Payment issues")
    st.write("- Restaurant queries")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Display conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Customer order ID input
order_id = st.text_input(
    "Order ID (optional)",
    placeholder="Example: ZOM1001"
)

# Customer input
user_input = st.chat_input("How can I help you today?")
if user_input:

    # Store customer message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate AI response
    with st.chat_message("assistant"):
        with st.spinner("AI is thinking..."):
            response = chatbot_response(
    user_input,
    order_id=order_id.strip() or None
)
            st.markdown(response)

    # Store AI response
    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })
