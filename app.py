"""
Streamlit chatbot UI for the HR Policy Assistant.

Provides a ChatGPT-like interface where employees can ask HR policy
questions and receive grounded answers with source citations.
"""

import streamlit as st

from chatbot import (
    ChatbotError,
    ConfigurationError,
    HRPolicyChatbot,
    LLMError,
)
from utils.guardrails import validate_query
from utils.retriever import IndexLoadError, RetrievalError

# ---------------------------------------------------------------------------
# Page configuration — must be the first Streamlit command
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="HR Policy Assistant",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Suggested questions shown in the sidebar for quick exploration
# ---------------------------------------------------------------------------
SUGGESTED_QUESTIONS = [
    "What is the leave policy?",
    "What are employee benefits?",
    "What are reimbursement guidelines?",
]


# ---------------------------------------------------------------------------
# Custom CSS — modern, clean ChatGPT-inspired styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        /* Reduce default top padding for a tighter header */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 900px;
        }

        /* App title styling */
        .app-title {
            font-size: 1.75rem;
            font-weight: 700;
            color: #1a1a2e;
            margin-bottom: 0.25rem;
        }

        .app-subtitle {
            font-size: 0.95rem;
            color: #6b7280;
            margin-bottom: 1.5rem;
        }

        /* Citation block shown below each assistant answer */
        .citation-box {
            background-color: #f8fafc;
            border-left: 3px solid #3b82f6;
            border-radius: 0 8px 8px 0;
            padding: 0.75rem 1rem;
            margin-top: 0.75rem;
            font-size: 0.85rem;
            color: #374151;
        }

        .citation-label {
            font-weight: 600;
            color: #1e40af;
            margin-bottom: 0.35rem;
        }

        .citation-item {
            margin: 0.15rem 0;
        }

        /* Sidebar section headings */
        .sidebar-heading {
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #9ca3af;
            margin-bottom: 0.5rem;
        }

        /* Suggested-question buttons in the sidebar */
        div[data-testid="stSidebar"] .stButton > button {
            width: 100%;
            text-align: left;
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            background-color: #ffffff;
            color: #374151;
            font-size: 0.875rem;
            padding: 0.6rem 0.85rem;
            transition: background-color 0.15s, border-color 0.15s;
        }

        div[data-testid="stSidebar"] .stButton > button:hover {
            background-color: #eff6ff;
            border-color: #93c5fd;
            color: #1d4ed8;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------

def init_session_state() -> None:
    """
    Initialise Streamlit session variables on first load.

    messages: list of dicts with keys:
        - role:      "user" or "assistant"
        - content:   message text
        - citations: list of source strings (assistant only, optional)
    """
    if "messages" not in st.session_state:
        st.session_state.messages = []


def append_message(
    role: str,
    content: str,
    citations: list[str] | None = None,
) -> None:
    """Add a message to the session chat history."""
    st.session_state.messages.append(
        {
            "role": role,
            "content": content,
            "citations": citations or [],
        }
    )


# ---------------------------------------------------------------------------
# UI rendering helpers
# ---------------------------------------------------------------------------

def render_citations(citations: list[str]) -> None:
    """
    Display source citations below an assistant answer.

    Citations come from the RAG retriever (document name + page number)
    and are shown in a styled box for easy reference.
    """
    if not citations:
        return

    items_html = "".join(
        f'<div class="citation-item">📄 {cite}</div>' for cite in citations
    )
    st.markdown(
        f"""
        <div class="citation-box">
            <div class="citation-label">Sources</div>
            {items_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_chat_history() -> None:
    """
    Replay the full conversation from session state.

    Iterates over all stored messages and renders them in chat bubbles,
    including citation blocks for past assistant responses.
    """
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("citations"):
                render_citations(message["citations"])


def render_header() -> None:
    """Display the main page title and description."""
    st.markdown('<p class="app-title">HR Policy Assistant</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="app-subtitle">'
        "Ask questions about company HR policies. "
        "Answers are grounded in the official policy document."
        "</p>",
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    """
    Render the left sidebar with suggested questions and utility controls.

    Suggested questions let users explore common topics with one click.
    The Clear Chat button resets the session conversation history.
    """
    with st.sidebar:
        st.markdown("### 📋 HR Assistant")
        st.markdown(
            '<p class="sidebar-heading">Suggested Questions</p>',
            unsafe_allow_html=True,
        )

        # One button per suggested question — clicking queues it for processing
        for index, question in enumerate(SUGGESTED_QUESTIONS):
            if st.button(question, key=f"suggested_{index}", use_container_width=True):
                st.session_state.pending_prompt = question

        st.divider()

        # Reset conversation history
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        # Force-reload chatbot after code changes (clears Streamlit cache)
        if st.button("🔄 Reload Assistant", use_container_width=True):
            st.cache_resource.clear()
            st.rerun()

        st.divider()

        # Brief usage tips for new users
        st.markdown(
            '<p class="sidebar-heading">Tips</p>',
            unsafe_allow_html=True,
        )
        st.caption(
            "• Ask about leave, benefits, or workplace policies\n\n"
            "• Answers cite the source document and page\n\n"
            "• Off-topic questions are automatically blocked"
        )


# ---------------------------------------------------------------------------
# Chatbot loading — cached so the model loads only once per session
# ---------------------------------------------------------------------------

# Bump this string whenever chatbot.py API changes to invalidate stale cache
_CHATBOT_CACHE_VERSION = "v2-chat-history"


@st.cache_resource(show_spinner="Loading HR Policy Assistant...")
def load_chatbot(cache_version: str = _CHATBOT_CACHE_VERSION) -> HRPolicyChatbot:
    """
    Load and cache the RAG chatbot for the duration of the session.

    Caching avoids re-initialising the FAISS index and Ollama client
    on every user interaction. cache_version busts the cache after code updates.
    """
    del cache_version  # only used to invalidate cache when version changes
    return HRPolicyChatbot()


# ---------------------------------------------------------------------------
# Message processing — validate, query, store
# ---------------------------------------------------------------------------

def process_user_message(prompt: str, chatbot: HRPolicyChatbot) -> None:
    """
    Handle a single user question end to end.

    Steps:
      1. Run input guardrails (off-topic, injection, sensitive data)
      2. Append the user message to session history
      3. Call the RAG chatbot and collect answer + citations
      4. Append the assistant response to session history
      5. Re-render the page so the new messages appear immediately
    """
    # Snapshot history BEFORE adding the new message (needed for follow-ups)
    prior_history = list(st.session_state.messages)

    # Guardrail check before hitting the LLM
    is_valid, error_message = validate_query(prompt)
    if not is_valid:
        append_message("user", prompt)
        append_message("assistant", error_message or "Invalid question.")
        st.rerun()
        return

    # Store the user's question in history
    append_message("user", prompt)

    # Display the user bubble immediately
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate and display the assistant response
    with st.chat_message("assistant"):
        with st.spinner("Searching policy document..."):
            try:
                result = chatbot.ask(prompt, chat_history=prior_history)
                answer = result.get("answer") or result.get("result", "")
                citations = result.get("citations", [])
            except (LLMError, RetrievalError) as exc:
                answer = f"Sorry, I encountered an error: {exc}"
                citations = []
            except ChatbotError as exc:
                answer = f"Sorry, the assistant is unavailable: {exc}"
                citations = []

        st.markdown(answer)
        render_citations(citations)

    # Persist the assistant reply (with citations) to session history
    append_message("assistant", answer, citations=citations)
    st.rerun()


# ---------------------------------------------------------------------------
# Main application entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Build and run the Streamlit chat interface.

    Layout:
      - Sidebar: suggested questions + clear chat
      - Main area: chat history + chat input box
    """
    init_session_state()
    render_sidebar()
    render_header()

    # Attempt to load the chatbot — show setup instructions on failure
    try:
        chatbot = load_chatbot()
    except IndexLoadError as exc:
        st.error(str(exc))
        st.info(
            "Run `python ingest.py` after placing **HR_Policy.pdf** "
            "in the `data/` folder."
        )
        return
    except ConfigurationError as exc:
        st.error(str(exc))
        st.info(
            "**No API key needed.** This app uses the free local Ollama model.\n\n"
            "1. Start Ollama: `ollama serve`\n"
            "2. Pull a model: `ollama pull llama3`\n"
            "3. Refresh this page"
        )
        return
    except ChatbotError as exc:
        st.error(f"Failed to start the assistant: {exc}")
        return

    # Render all previous messages from the session
    render_chat_history()

    # Process a suggested question clicked in the sidebar (if any)
    if pending := st.session_state.pop("pending_prompt", None):
        process_user_message(pending, chatbot)
        return

    # ChatGPT-style input box pinned to the bottom of the page
    if user_input := st.chat_input("Ask an HR policy question..."):
        process_user_message(user_input, chatbot)


if __name__ == "__main__":
    main()
