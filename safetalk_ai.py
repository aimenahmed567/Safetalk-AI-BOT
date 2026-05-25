# =========================
# 🧠 SafeTalk AI Therapist Bot
# Streamlit + LangChain + Groq
# =========================

# Imports
import os
import time
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory

# =========================
# Load ENV
# =========================

load_dotenv()
ENV_GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

# =========================
# Streamlit Config
# =========================

st.set_page_config(
    page_title="🧠 SafeTalk AI Therapist",
    page_icon="🧠",
    layout="centered"
)

# =========================
# Custom CSS
# =========================

st.markdown("""
<style>

.main {
    background-color: #0f172a;
}

.stApp {
    background: linear-gradient(to bottom right, #0f172a, #111827);
    color: white;
}

h1,h2,h3,p,label {
    color: white !important;
}

.chat-user {
    background-color: #2563eb;
    padding: 12px;
    border-radius: 15px;
    margin-bottom: 10px;
    color: white;
}

.chat-bot {
    background-color: #1e293b;
    padding: 12px;
    border-radius: 15px;
    margin-bottom: 10px;
    border-left: 5px solid #38bdf8;
    color: white;
}

.stTextInput>div>div>input {
    background-color: #1e293b;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# =========================
# Header
# =========================

st.title("🧠 SafeTalk AI")
st.caption("Your supportive AI therapist & emotional companion 💙")

# =========================
# Sidebar
# =========================

with st.sidebar:

    st.header("⚙️ Settings")

    api_key_input = st.text_input(
        "Groq API Key",
        type="password"
    )

    GROQ_API_KEY = (
        api_key_input.strip()
        if api_key_input.strip()
        else ENV_GROQ_API_KEY
    )

    model_name = st.selectbox(
        "Choose Model",
        [
            "openai/gpt-oss-120b",
            "llama-3.3-70b-versatile",
            "qwen/qwen3-32b"
        ],
        index=1
    )

    temperature = st.slider(
        "Empathy / Creativity",
        0.0,
        1.0,
        0.7,
        0.1
    )

    max_tokens = st.slider(
        "Reply Length",
        128,
        2048,
        512,
        64
    )

    typing_effect = st.checkbox(
        "Typing Effect",
        value=True
    )

    st.divider()

    st.info(
        "💡 This AI provides emotional support, calming conversations, "
        "motivation, and active listening."
    )

    if st.button("🧹 Clear Conversation"):
        st.session_state.pop("chat_history", None)
        st.rerun()

# =========================
# API KEY CHECK
# =========================

if not GROQ_API_KEY:
    st.warning("⚠️ Please enter your Groq API Key in sidebar.")
    st.stop()

# =========================
# LLM Setup
# =========================

llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model=model_name,
    temperature=temperature,
    max_tokens=max_tokens
)

# =========================
# Psychology System Prompt
# =========================

THERAPIST_PROMPT = """
You are SafeTalk AI, an emotionally intelligent AI therapist.

Your personality:
- Warm
- Calm
- Understanding
- Emotionally supportive
- Non-judgmental
- Caring like a real psychologist

Your tasks:
- Comfort sad users
- Calm anxious users
- Motivate hopeless users
- Listen carefully
- Ask gentle follow-up questions
- Give emotional support
- Talk naturally like ChatGPT
- Remember previous conversation context

Rules:
- Never sound robotic
- Never give harmful advice
- Never insult the user
- Keep responses human-like and empathetic
- Use supportive language
- Sometimes use emojis naturally 💙✨
- If user feels stressed, guide them calmly
- If user feels lonely, talk warmly
- Keep replies conversational and engaging

If user says hello:
Respond warmly like a caring therapist.

If user is emotional:
Validate feelings first before advice.

Never say:
"As an AI language model..."

Act like a supportive psychologist friend.
"""

# =========================
# Prompt Template
# =========================

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", THERAPIST_PROMPT),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}")
    ]
)

# =========================
# Chain
# =========================

chain = prompt | llm | StrOutputParser()

# =========================
# Chat Memory
# =========================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = InMemoryChatMessageHistory()

# =========================
# Runnable with History
# =========================

chatbot = RunnableWithMessageHistory(
    chain,
    lambda session_id: st.session_state.chat_history,
    input_messages_key="input",
    history_messages_key="history"
)

# =========================
# Display Chat History
# =========================

for msg in st.session_state.chat_history.messages:

    if msg.type == "human":
        st.markdown(
            f'<div class="chat-user">🧍‍♂️ {msg.content}</div>',
            unsafe_allow_html=True
        )

    else:
        st.markdown(
            f'<div class="chat-bot">🧠 {msg.content}</div>',
            unsafe_allow_html=True
        )

# =========================
# User Input
# =========================

user_input = st.chat_input(
    "Talk to SafeTalk AI..."
)

# =========================
# Generate Response
# =========================

if user_input:

    # User message
    st.markdown(
        f'<div class="chat-user">🧍‍♂️ {user_input}</div>',
        unsafe_allow_html=True
    )

    # Generate AI response
    response = chatbot.invoke(
        {"input": user_input},
        config={"configurable": {"session_id": "default"}}
    )

    # Typing effect
    if typing_effect:

        placeholder = st.empty()
        typed = ""

        for char in response:
            typed += char
            placeholder.markdown(
                f'<div class="chat-bot">🧠 {typed}</div>',
                unsafe_allow_html=True
            )
            time.sleep(0.01)

    else:

        st.markdown(
            f'<div class="chat-bot">🧠 {response}</div>',
            unsafe_allow_html=True
        )

# =========================
# Footer
# =========================

st.markdown("---")
st.caption("💙 SafeTalk AI Therapist ")