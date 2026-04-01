# app.py
import os
from pathlib import Path
import streamlit as st
from openai import OpenAI

# ---------- CONFIG ----------
st.set_page_config(page_title="Info about DSF 5.0 Fellows", layout="wide")

CONTEXT_FILE = Path("fellows.txt")
TEMPERATURE = 0.3

# Use Streamlit secrets for API key
OPENAI_API_KEY = st.secrets.get("OPENAI_API_KEY")
MODEL_NAME = st.secrets.get("OPENAI_MODEL", "gpt-3.5-turbo")

# ---------- VALIDATIONS ----------
if not OPENAI_API_KEY:
    st.error("OpenAI API key is missing in st.secrets")
    st.stop()

if not CONTEXT_FILE.exists():
    st.error(f"{CONTEXT_FILE} not found on the backend")
    st.stop()

context_text = CONTEXT_FILE.read_text(encoding="utf-8").strip()
if not context_text:
    st.error("Context is empty")
    st.stop()

# ---------- CHUNKING ----------
def chunk_text(text, chunk_size=500):
    """Split context into word chunks."""
    words = text.split()
    return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]

chunks = chunk_text(context_text)

# ---------- SIMPLE RETRIEVAL ----------
def retrieve_relevant_chunks(query, chunks, top_k=3):
    """Retrieve top_k chunks based on keyword overlap."""
    query_words = set(query.lower().split())
    scored = []

    for chunk in chunks:
        chunk_words = set(chunk.lower().split())
        score = len(query_words & chunk_words)
        scored.append((score, chunk))

    scored.sort(reverse=True, key=lambda x: x[0])
    return [c for _, c in scored[:top_k]]

# ---------- INIT OPENAI CLIENT ----------
client = OpenAI(api_key=OPENAI_API_KEY)

base_messages = [
    {
        "role": "system",
        "content": (
            "You are ClickAI, a helpful assistant that chats with the user about their context. "
            "Use retrieved context snippets as your main source of truth. "
            "If the answer is not in the context, say: 'Note, this is not from your context'. "
            "Be concise and conversational."
        )
    }
]

# ---------- STREAMLIT INTERFACE ----------
st.title("Info about DSF 5.0 Fellows")
st.write("Ask me anything about the AI/ML fellows, and I'll do my best to help!")

# Session state for conversation memory
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []

# ---------- DISPLAY CHAT HISTORY ----------
for message in st.session_state.conversation_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------- CHAT INPUT AT THE BOTTOM ----------
user_input = st.chat_input("Type your message here...")

if user_input:
    # Show user message immediately
    with st.chat_message("user"):
        st.markdown(user_input)

    # Save user message
    st.session_state.conversation_history.append(
        {"role": "user", "content": user_input}
    )

    # Retrieve relevant context
    relevant_chunks = retrieve_relevant_chunks(user_input, chunks)
    context_block = "\n\n".join(relevant_chunks)

    # Build messages
    messages = (
        base_messages
        + st.session_state.conversation_history
        + [
            {"role": "system", "content": f"Relevant context:\n\n{context_block}"}
        ]
    )

    # Query OpenAI
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=TEMPERATURE,
    )

    answer = response.choices[0].message.content.strip()

    # Show assistant response
    with st.chat_message("assistant"):
        st.markdown(answer)

    # Save assistant response
    st.session_state.conversation_history.append(
        {"role": "assistant", "content": answer}
    )