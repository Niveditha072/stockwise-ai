import json
import requests
import streamlit as st
import re

API_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "phi3:mini"
DEFAULT_TEMPERATURE = 0.4

# ----------------------- Helpers -----------------------

def ollama_chat_stream(messages, model=DEFAULT_MODEL, temperature=DEFAULT_TEMPERATURE):
    """Yield chunks from Ollama streaming API."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {"temperature": float(temperature)},
    }
    with requests.post(API_URL, json=payload, stream=True, timeout=600) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            data = json.loads(line.decode("utf-8"))
            if "message" in data and "content" in data["message"]:
                yield data["message"]["content"]
            if data.get("done"):
                break

def build_messages_from_history(history, keep_last=10):
    """Convert our stored history into Ollama messages, trimmed."""
    msgs = []
    for m in history[-keep_last:]:
        if m["role"] in ("user", "assistant", "system"):
            msgs.append({"role": m["role"], "content": m["content"]})
    return msgs

def check_link(url):
    """Return True if the URL is valid (status 200)."""
    try:
        r = requests.head(url, allow_redirects=True, timeout=5)
        return r.status_code == 200
    except:
        return False

def sanitize_links(text):
    """Keep only valid links, remove broken ones."""
    url_pattern = r"(https?://\S+)"
    urls = re.findall(url_pattern, text)
    for url in urls:
        if check_link(url):  # ✅ keep working links
            replacement = f"[{url}]({url})"
            text = text.replace(url, replacement)
        else:
            text = text.replace(url, "")  # ❌ remove dead links
    return text

# ----------------------- Chatbot Renderer -----------------------

def render_chatbot():
    """Show the chatbot page with WhatsApp-like UI"""
    st.title("🤖 Stock Market AI Assistant")

    # Inject CSS for WhatsApp-like alignment
    st.markdown(
        """
        <style>
        .chat-container {
            display: flex;
            flex-direction: column;
            gap: 8px;
            margin-bottom: 1rem;
        }
        .chat-row {
            display: flex;
            align-items: flex-end;
            gap: 6px;
        }
        .chat-bubble {
            padding: 8px 12px;
            border-radius: 12px;
            max-width: 70%;
            word-wrap: break-word;
            color: white;
        }
        .assistant-row {
            justify-content: flex-start;
        }
        .assistant-bubble {
            background-color: #444; /* grey */
        }
        .user-row {
            justify-content: flex-end;
        }
        .user-bubble {
            background-color: #25D366; /* WhatsApp green */
        }
        .chat-icon {
            font-size: 20px;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    # Disclaimer BELOW input box
    st.markdown(
        """
        <div style='
            background-color: var(--background-color-secondary);
            padding: 8px;
            border-radius: 8px;
            text-align: center;
            margin-top: 10px;
         '>
            <span style='color: var(--text-color); font-weight: bold;'> Disclaimer:</span>
            <span style='color: var(--text-color);'> This chatbot may be inaccurate. Please confirm before making trading decisions.</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    # ---- Session state setup ----
    if "history" not in st.session_state:
        st.session_state.history = [{"role": "assistant", "content": "Hi! Ask me anything."}]
    if "phase" not in st.session_state:
        st.session_state.phase = "idle"
    if "curr_messages" not in st.session_state:
        st.session_state.curr_messages = None
    if "partial_reply" not in st.session_state:
        st.session_state.partial_reply = ""
    if "stop_requested" not in st.session_state:
        st.session_state.stop_requested = False

    # ----------------------- Chat Display -----------------------
    st.markdown("<div class='chat-container'>", unsafe_allow_html=True)
    for msg in st.session_state.history:
        clean_content = sanitize_links(msg["content"])  # ✅ clean links here
        if msg["role"] == "assistant":
            st.markdown(
                f"""
                <div class='chat-row assistant-row'>
                    <div class='chat-icon'>🤖</div>
                    <div class='chat-bubble assistant-bubble'>{clean_content}</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"""
                <div class='chat-row user-row'>
                    <div class='chat-bubble user-bubble'>{clean_content}</div>
                    <div class='chat-icon'>👤</div>
                </div>
                """,
                unsafe_allow_html=True
            )
    st.markdown("</div>", unsafe_allow_html=True)

    # ----------------------- Idle Phase -----------------------
    if st.session_state.phase == "idle":
        user_msg = st.chat_input("Type your message...")
        if user_msg:
            st.session_state.history.append({"role": "user", "content": user_msg})
            msgs = build_messages_from_history(st.session_state.history, keep_last=10)
            st.session_state.curr_messages = msgs
            st.session_state.partial_reply = ""
            st.session_state.stop_requested = False
            st.session_state.phase = "generating"
            st.rerun()

    # ----------------------- Generating Phase -----------------------
    elif st.session_state.phase == "generating":
        if st.session_state.stop_requested:
            st.session_state.history.append(
                {"role": "assistant", "content": st.session_state.partial_reply}
            )
            st.session_state.curr_messages = None
            st.session_state.partial_reply = ""
            st.session_state.stop_requested = False
            st.session_state.phase = "idle"
            st.rerun()

        # Stream response inside assistant bubble
        st.markdown("<div class='chat-row assistant-row'>", unsafe_allow_html=True)
        st.markdown("<div class='chat-icon'>🤖</div>", unsafe_allow_html=True)
        st.markdown("<div class='chat-bubble assistant-bubble'>", unsafe_allow_html=True)

        output = st.empty()
        if st.button("⏹ Stop Generating"):
            st.session_state.stop_requested = True
            st.rerun()

        try:
            for chunk in ollama_chat_stream(st.session_state.curr_messages,
                                            model=DEFAULT_MODEL,
                                            temperature=DEFAULT_TEMPERATURE):
                st.session_state.partial_reply += chunk
                output.markdown(sanitize_links(st.session_state.partial_reply))  # ✅ sanitize live
            st.session_state.history.append(
                {"role": "assistant", "content": st.session_state.partial_reply}
            )
        except Exception as e:
            if not st.session_state.partial_reply:
                st.session_state.partial_reply = f"⚠️ Error while generating: {e}"
            output.markdown(sanitize_links(st.session_state.partial_reply))
            st.session_state.history.append(
                {"role": "assistant", "content": st.session_state.partial_reply}
            )

        st.markdown("</div>", unsafe_allow_html=True)  # close bubble
        st.markdown("</div>", unsafe_allow_html=True)  # close row

        st.session_state.curr_messages = None
        st.session_state.partial_reply = ""
        st.session_state.phase = "idle"
        st.rerun()

# ----------------------- Run App -----------------------
if __name__ == "__main__":
    render_chatbot()
