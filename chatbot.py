"""
RAG chatbot powered by a free local LLM via Ollama.

Pipeline:
  1. Retrieve relevant HR policy chunks (FAISS semantic search)
  2. Inject chunks into a strict prompt template
  3. Generate a grounded, concise answer with source citations

No API key required — runs entirely on your machine through Ollama.
"""

from __future__ import annotations

import logging
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

from utils.conversation import (
    contextualize_query,
    format_chat_history,
    is_follow_up_question,
)
from utils.guardrails import (
    LOW_CONFIDENCE_RESPONSE,
    check_retrieval_confidence,
    run_input_guardrails,
    run_output_guardrails,
)
from utils.retriever import (
    HRPolicyRetriever,
    IndexLoadError,
    RetrievedChunk,
    RetrievalError,
)

load_dotenv()

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
VECTORSTORE_DIR = BASE_DIR / "vectorstore"

# Free local model via Ollama — override in .env if you prefer another model
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3:latest")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Prompt template — strict grounding rules to prevent hallucinations
PROMPT_TEMPLATE = """You are an HR Policy Assistant for a company.

Your job is to answer employee questions using ONLY the retrieved policy excerpts below.

STRICT RULES — follow every one:
1. Use ONLY the information inside the <context> block. Do not use outside knowledge.
2. If the context does not contain enough information to answer, respond EXACTLY with:
   "I couldn't find that information in the HR policy document."
3. NEVER invent, guess, or assume policies, numbers, dates, or benefits not stated in the context.
4. NEVER answer questions unrelated to the provided HR policy content.
5. Keep your answer concise: 2–4 sentences maximum.
6. Write in a professional, clear tone.
7. When you answer, briefly reference which source and page the information comes from
   (e.g. "According to HR_Policy.pdf, page 1, ...").
8. If the user asks a follow-up (e.g. "explain in simple language", "tell me more"),
   answer about the SAME topic as the previous exchange — do not switch to a different policy topic.
9. If asked to simplify, rephrase the same facts from the context in plain, easy-to-understand language.

<chat_history>
{chat_history}
</chat_history>

<context>
{context}
</context>

Current question: {question}

Answer:"""


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ChatbotError(Exception):
    """Base exception for chatbot operations."""


class ConfigurationError(ChatbotError):
    """Raised when Ollama is not running or the model is unavailable."""


class LLMError(ChatbotError):
    """Raised when the local LLM call fails."""


# ---------------------------------------------------------------------------
# Response type
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChatResponse:
    """
    Structured response from the HR Policy chatbot.

    Attributes:
        answer:    Concise, grounded answer text (includes source citations).
        citations: List of unique source citations (document + page).
        question:  The original user question.
        sources:   Retrieved chunks used to generate the answer.
    """

    answer: str
    citations: list[str]
    question: str
    sources: list[RetrievedChunk]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def check_ollama_available() -> None:
    """
    Verify that the Ollama server is running locally.

    Ollama must be started before using the chatbot:
        ollama serve          # if not already running
        ollama pull llama3    # download the model once

    Raises:
        ConfigurationError: If Ollama is not reachable.
    """
    tags_url = f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(tags_url, timeout=5) as response:
            if response.status != 200:
                raise ConfigurationError(
                    f"Ollama server returned status {response.status}."
                )
    except urllib.error.URLError as exc:
        raise ConfigurationError(
            "Ollama is not running. Start it with:\n"
            "  ollama serve\n"
            "Then pull a free model:\n"
            "  ollama pull llama3"
        ) from exc


def format_context(chunks: list[RetrievedChunk]) -> str:
    """
    Format retrieved chunks into a labelled context block for the prompt.

    Each excerpt is tagged with its source document and page number so the
    LLM can cite them and stay grounded in the retrieved text.
    """
    if not chunks:
        return "No relevant policy excerpts were found."

    parts: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        source = chunk.source or "Unknown document"
        page = chunk.page if chunk.page is not None else "N/A"
        parts.append(
            f"[Excerpt {index} | Source: {source} | Page: {page}]\n{chunk.content.strip()}"
        )

    return "\n\n".join(parts)


def build_citations(chunks: list[RetrievedChunk]) -> list[str]:
    """
    Build a deduplicated list of source citations from retrieved chunks.

    Example output: ["HR_Policy.pdf, page 1", "HR_Policy.pdf, page 3"]
    """
    seen: set[tuple[str | None, int | None]] = set()
    citations: list[str] = []

    for chunk in chunks:
        key = (chunk.source, chunk.page)
        if key in seen:
            continue
        seen.add(key)

        source = chunk.source or "Unknown document"
        if chunk.page is not None:
            citations.append(f"{source}, page {chunk.page}")
        else:
            citations.append(source)

    return citations


def append_citations(answer: str, citations: list[str]) -> str:
    """
    Ensure the final answer always ends with an explicit Sources line.

    If the LLM already included a Sources line, leave the answer unchanged.
    """
    if not citations:
        return answer.strip()

    if "sources:" in answer.lower():
        return answer.strip()

    citation_line = "Sources: " + "; ".join(citations)
    return f"{answer.strip()}\n\n{citation_line}"


def create_llm() -> ChatOllama:
    """
    Initialise the free local LLM via Ollama (no API key needed).

    Default model: llama3:latest
    Change with OLLAMA_MODEL in .env (e.g. phi3, gemma2, mistral).
    """
    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.1,
    )


def build_prompt_chain(llm: ChatOllama):
    """Build the LangChain prompt → LLM → string parser pipeline."""
    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["chat_history", "context", "question"],
    )
    return prompt | llm | StrOutputParser()


# ---------------------------------------------------------------------------
# Chatbot
# ---------------------------------------------------------------------------

class HRPolicyChatbot:
    """
    RAG chatbot that answers HR policy questions using a free local Ollama model.

    Usage:
        chatbot = HRPolicyChatbot()
        response = chatbot.ask("How many leave days do I get?")
        print(response["answer"])
    """

    def __init__(self, vectorstore_dir: Path = VECTORSTORE_DIR):
        """
        Initialise the retriever and local Ollama LLM.

        Args:
            vectorstore_dir: Path to the saved FAISS index.

        Raises:
            ConfigurationError: If Ollama is not running.
            IndexLoadError:     If the FAISS index cannot be loaded.
        """
        check_ollama_available()

        try:
            self.retriever = HRPolicyRetriever(vectorstore_dir)
        except IndexLoadError:
            raise
        except Exception as exc:
            raise ChatbotError(
                f"Failed to initialise retriever from '{vectorstore_dir}'."
            ) from exc

        self.llm = create_llm()
        self.chain = build_prompt_chain(self.llm)

        logger.info("HRPolicyChatbot ready — model=%s (Ollama, free)", OLLAMA_MODEL)

    def ask(
        self,
        question: str,
        chat_history: list[dict] | None = None,
    ) -> dict:
        """
        Ask a question and return a grounded answer with source citations.

        Args:
            question:     User's HR policy question.
            chat_history: Prior conversation turns for follow-up context.

        Returns:
            Dict with keys:
              - result:    Answer text (backward-compatible with app.py)
              - answer:    Same as result
              - citations: List of source citation strings
              - sources:   Retrieved chunks used as context
              - question:  Normalised question

        Raises:
            ValueError:       If the question is empty.
            RetrievalError:   If semantic search fails.
            LLMError:         If the Ollama LLM call fails.
        """
        response = self.get_response(question, chat_history=chat_history)
        return {
            "result": response.answer,
            "answer": response.answer,
            "citations": response.citations,
            "sources": response.sources,
            "question": response.question,
        }

    def get_response(
        self,
        question: str,
        chat_history: list[dict] | None = None,
    ) -> ChatResponse:
        """
        Ask a question and return a structured ChatResponse.

        Steps:
          1. Contextualize follow-up questions using chat history
          2. Retrieve top-k policy chunks from FAISS
          3. Format chunks + history into the prompt
          4. Send to the local Ollama LLM
          5. Append source citations to the final answer

        Args:
            question:     User's HR policy question.
            chat_history: Prior turns (used for follow-ups like "explain simply").

        Returns:
            ChatResponse with answer, citations, and source chunks.

        Raises:
            ValueError:     If the question is empty.
            RetrievalError: If semantic search fails.
            LLMError:       If the Ollama LLM call fails.
        """
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question cannot be empty.")

        # Input guardrails — injection, sensitive data, off-topic (Guardrails 2, 3, 5)
        input_check = run_input_guardrails(cleaned_question)
        if not input_check.passed:
            return ChatResponse(
                answer=input_check.message or "",
                citations=[],
                question=cleaned_question,
                sources=[],
            )

        # Expand vague follow-ups so retrieval stays on the same topic
        # e.g. "explain in simple language" → "What is the leave policy? — explain..."
        retrieval_query = contextualize_query(cleaned_question, chat_history)
        history_text = format_chat_history(chat_history)

        if is_follow_up_question(cleaned_question):
            logger.info(
                "Follow-up detected — retrieval query: '%s'", retrieval_query[:80]
            )

        # Step 1: Semantic search using the contextualized query
        try:
            retrieval = self.retriever.retrieve(retrieval_query)
        except RetrievalError:
            raise
        except Exception as exc:
            raise RetrievalError(
                f"Failed to retrieve context for: '{retrieval_query[:80]}'"
            ) from exc

        chunks = retrieval.chunks

        # Guardrail 4 — use contextualized query for confidence scoring on follow-ups
        confidence_check = check_retrieval_confidence(retrieval_query, chunks)
        if not confidence_check.passed:
            return ChatResponse(
                answer=confidence_check.message or LOW_CONFIDENCE_RESPONSE,
                citations=[],
                question=cleaned_question,
                sources=[],
            )

        context = format_context(chunks)
        citations = build_citations(chunks)

        # Step 3: Call the free local Ollama model with context + chat history
        try:
            raw_answer = self.chain.invoke(
                {
                    "chat_history": history_text,
                    "context": context,
                    "question": cleaned_question,
                }
            )
        except Exception as exc:
            raise LLMError(
                f"Ollama LLM call failed for model '{OLLAMA_MODEL}'. "
                "Ensure Ollama is running: ollama serve"
            ) from exc

        # Step 4: Output guardrails — redact secrets, verify grounding (Guardrails 1, 5)
        output_check = run_output_guardrails(raw_answer, context_chunks=chunks)
        safe_answer = output_check.message if output_check.passed else (
            output_check.message or LOW_CONFIDENCE_RESPONSE
        )

        # Step 5: Ensure citations are always present in the final answer
        final_answer = append_citations(safe_answer or "", citations)

        logger.info(
            "Answered question '%s' using %d source chunk(s)",
            cleaned_question[:60],
            len(chunks),
        )

        return ChatResponse(
            answer=final_answer,
            citations=citations,
            question=cleaned_question,
            sources=chunks,
        )
