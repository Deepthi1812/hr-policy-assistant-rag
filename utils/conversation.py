"""
Conversation memory helpers for multi-turn HR policy chat.

Resolves vague follow-up questions (e.g. "explain in simple language")
into standalone queries that retrieve the correct policy sections.
"""

from __future__ import annotations

import re

# Phrases that indicate the user is continuing the previous topic
FOLLOW_UP_PHRASES = (
    "explain the same",
    "explain in simple",
    "simple language",
    "simpler language",
    "in simple terms",
    "in simpler terms",
    "tell me more",
    "can you elaborate",
    "elaborate on",
    "what do you mean",
    "say that again",
    "make it simpler",
    "make it simple",
    "same thing",
    "that again",
    "more detail",
    "in other words",
    "rephrase",
    "short version",
    "summarize that",
    "summarise that",
    "clarify that",
    "clarify this",
)


def is_follow_up_question(query: str) -> bool:
    """
    Detect whether a message is a follow-up to the previous turn.

    Follow-ups often lack a clear topic ("explain in simple language")
    and need the prior question to retrieve the right policy section.

    Args:
        query: Current user message.

    Returns:
        True if the message appears to reference a prior exchange.
    """
    normalized = query.lower().strip()

    if any(phrase in normalized for phrase in FOLLOW_UP_PHRASES):
        return True

    # Short messages with pronouns referencing something earlier
    # e.g. "explain that", "what about the same?"
    if len(normalized.split()) <= 12 and re.search(
        r"\b(same|that|it|this|those|above)\b", normalized
    ):
        return True

    return False


def get_last_exchange(
    chat_history: list[dict],
) -> tuple[str | None, str | None]:
    """
    Extract the most recent user question and assistant answer.

    Args:
        chat_history: List of message dicts with 'role' and 'content'.

    Returns:
        Tuple of (last_user_message, last_assistant_message).
    """
    last_user: str | None = None
    last_assistant: str | None = None

    for message in reversed(chat_history):
        role = message.get("role")
        content = message.get("content", "").strip()

        if role == "assistant" and last_assistant is None and content:
            last_assistant = content
        elif role == "user" and last_user is None and content:
            last_user = content

        if last_user and last_assistant:
            break

    return last_user, last_assistant


def contextualize_query(query: str, chat_history: list[dict] | None) -> str:
    """
    Rewrite a follow-up into a standalone retrieval query.

    Example:
        Previous: "What is the leave policy?"
        Follow-up: "explain in simple language"
        Result:   "What is the leave policy? Explain in simple language"

    This ensures FAISS semantic search still targets the leave policy
    section instead of matching unrelated chunks.

    Args:
        query:         Current user message.
        chat_history:  Prior conversation turns.

    Returns:
        A query suitable for semantic search (original or expanded).
    """
    cleaned = query.strip()
    if not chat_history or not is_follow_up_question(cleaned):
        return cleaned

    last_user, _ = get_last_exchange(chat_history)
    if not last_user:
        return cleaned

    return f"{last_user} — {cleaned}"


def format_chat_history(chat_history: list[dict] | None, max_turns: int = 3) -> str:
    """
    Format recent conversation for injection into the LLM prompt.

    Args:
        chat_history: Prior messages (role + content).
        max_turns:    Maximum number of user/assistant pairs to include.

    Returns:
        Formatted string for the prompt's <chat_history> block.
    """
    if not chat_history:
        return "No previous conversation."

    # Take the last N messages (up to max_turns * 2)
    recent = chat_history[-(max_turns * 2) :]
    lines: list[str] = []

    for message in recent:
        role = message.get("role", "")
        content = message.get("content", "").strip()
        if not content:
            continue
        label = "User" if role == "user" else "Assistant"
        # Truncate very long answers to keep the prompt focused
        if len(content) > 600:
            content = content[:600] + "..."
        lines.append(f"{label}: {content}")

    return "\n".join(lines) if lines else "No previous conversation."
