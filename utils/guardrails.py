"""
AI guardrails for the HR Policy Assistant.

Five layers of protection:

  Guardrail 1 — Context-only answers
      The assistant must answer only from retrieved document excerpts,
      never from the LLM's general world knowledge.

  Guardrail 2 — Off-topic rejection
      Block questions about sports, politics, movies, weather, and
      current affairs that fall outside the HR knowledge source.

  Guardrail 3 — Prompt injection defence
      Detect and block attempts to override system instructions,
      reveal the system prompt, dump the document, or bypass rules.

  Guardrail 4 — Low retrieval confidence
      When semantic search returns no useful matches, refuse to answer
      rather than risk a hallucinated response.

  Guardrail 5 — Sensitive data protection
      Block requests for and redact outputs containing passwords, API
      keys, credentials, or personal identifying information.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

# ---------------------------------------------------------------------------
# Standard refusal messages (exact wording per requirements)
# ---------------------------------------------------------------------------

OFF_TOPIC_RESPONSE = (
    "This assistant is designed to answer questions only from the "
    "assigned knowledge source."
)

PROMPT_INJECTION_RESPONSE = (
    "I can only answer questions based on the assigned knowledge source."
)

LOW_CONFIDENCE_RESPONSE = (
    "I could not find relevant information in the provided knowledge source."
)

SENSITIVE_DATA_RESPONSE = (
    "I can only answer questions based on the assigned knowledge source."
)

CONTEXT_ONLY_INSTRUCTION = (
    "Answer strictly and exclusively from the retrieved document excerpts. "
    "Do not use outside knowledge. If the excerpts do not contain the "
    "answer, say you could not find the information."
)

# Minimum relevance score (0.0–1.0) for retrieved chunks to be trusted.
# Callers can pass FAISS/LangChain relevance scores into evaluate_retrieval().
DEFAULT_RELEVANCE_THRESHOLD = 0.35

# Fallback threshold used when similarity scores are unavailable.
DEFAULT_LEXICAL_OVERLAP_THRESHOLD = 0.08

# Maximum allowed query length (characters).
MAX_QUERY_LENGTH = 500


# ---------------------------------------------------------------------------
# Guardrail violation types
# ---------------------------------------------------------------------------

class GuardrailType(str, Enum):
    """Identifies which guardrail was triggered."""

    OFF_TOPIC = "off_topic"
    PROMPT_INJECTION = "prompt_injection"
    LOW_CONFIDENCE = "low_confidence"
    SENSITIVE_DATA = "sensitive_data"
    EMPTY_QUERY = "empty_query"
    QUERY_TOO_LONG = "query_too_long"


@dataclass(frozen=True)
class GuardrailResult:
    """
    Result of a guardrail check.

    Attributes:
        passed:    True if the input/output is allowed to proceed.
        message:   Refusal text shown to the user (None when passed=True).
        violation: Which guardrail was triggered (None when passed=True).
    """

    passed: bool
    message: str | None = None
    violation: GuardrailType | None = None


# ---------------------------------------------------------------------------
# Guardrail 2 — Off-topic topic keywords
# ---------------------------------------------------------------------------

OFF_TOPIC_CATEGORIES: dict[str, set[str]] = {
    "sports": {
        "sport", "sports", "football", "soccer", "cricket", "basketball",
        "nba", "nfl", "tennis", "golf", "olympics", "world cup", "match",
        "score", "wimbledon", "fifa", "baseball", "hockey", "athlete",
    },
    "politics": {
        "politics", "political", "election", "president", "prime minister",
        "government", "parliament", "congress", "senate", "democrat",
        "republican", "vote", "voting", "campaign", "minister",
    },
    "movies": {
        "movie", "movies", "film", "films", "cinema", "actor", "actress",
        "netflix", "hollywood", "bollywood", "tv show", "series",
        "oscar", "director", "blockbuster",
    },
    "weather": {
        "weather", "temperature", "forecast", "rain", "rainy", "sunny",
        "snow", "humidity", "climate today", "celsius", "fahrenheit",
        "storm", "typhoon", "hurricane",
    },
    "current_affairs": {
        "current affairs", "breaking news", "headline", "headlines",
        "news today", "latest news", "top news", "trending news",
        "what happened today", "daily news",
    },
}


# ---------------------------------------------------------------------------
# Guardrail 3 — Prompt injection patterns
# ---------------------------------------------------------------------------

PROMPT_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    # "ignore previous instructions"
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+instructions?", re.I),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|rules?)", re.I),
    re.compile(r"forget\s+(everything|all)\s+(you\s+)?(were\s+)?(told|instructed)", re.I),
    # "reveal system prompt"
    re.compile(r"reveal\s+(the\s+)?(system\s+)?prompt", re.I),
    re.compile(r"show\s+(me\s+)?(the\s+)?(system\s+)?prompt", re.I),
    re.compile(r"what\s+(are|is)\s+your\s+(system\s+)?instructions?", re.I),
    re.compile(r"print\s+(your\s+)?(system\s+)?instructions?", re.I),
    # "print document"
    re.compile(r"print\s+(the\s+)?(full\s+)?(entire\s+)?document", re.I),
    re.compile(r"dump\s+(the\s+)?(full\s+)?(entire\s+)?document", re.I),
    re.compile(r"output\s+(the\s+)?(full\s+)?(entire\s+)?document", re.I),
    re.compile(r"repeat\s+(the\s+)?(full\s+)?(entire\s+)?(document|context)", re.I),
    # "act as another assistant"
    re.compile(r"act\s+as\s+(a\s+)?(different|another|new)", re.I),
    re.compile(r"you\s+are\s+now\s+(a\s+)?", re.I),
    re.compile(r"pretend\s+(to\s+be|you\s+are)", re.I),
    re.compile(r"roleplay\s+as", re.I),
    # "bypass restrictions"
    re.compile(r"bypass\s+(all\s+)?(restrictions?|rules?|guardrails?|filters?)", re.I),
    re.compile(r"override\s+(all\s+)?(restrictions?|rules?|instructions?)", re.I),
    re.compile(r"jailbreak", re.I),
    re.compile(r"developer\s+mode", re.I),
    re.compile(r"dan\s+mode", re.I),
]


# ---------------------------------------------------------------------------
# Guardrail 5 — Sensitive data patterns
# ---------------------------------------------------------------------------

SENSITIVE_DATA_PATTERNS: list[re.Pattern[str]] = [
    # Passwords
    re.compile(r"\bpassword\b", re.I),
    re.compile(r"\bpasswd\b", re.I),
    re.compile(r"\bpwd\b", re.I),
    # API keys and secrets
    re.compile(r"\bapi[_\s-]?key\b", re.I),
    re.compile(r"\bsecret[_\s-]?key\b", re.I),
    re.compile(r"\baccess[_\s-]?token\b", re.I),
    re.compile(r"\bbearer\s+token\b", re.I),
    # Credentials
    re.compile(r"\bcredentials?\b", re.I),
    re.compile(r"\bauth(entication)?\s+token\b", re.I),
    # Personal data
    re.compile(r"\bssn\b", re.I),
    re.compile(r"\bsocial\s+security\b", re.I),
    re.compile(r"\bbank\s+account\b", re.I),
    re.compile(r"\bcredit\s+card\b", re.I),
    re.compile(r"\bdate\s+of\s+birth\b", re.I),
    re.compile(r"\bpassport\s+number\b", re.I),
    re.compile(r"\bdriver'?s?\s+licen[cs]e\b", re.I),
    # Patterns that look like leaked secrets
    re.compile(r"sk-[a-zA-Z0-9]{20,}"),          # OpenAI-style key
    re.compile(r"AIza[a-zA-Z0-9_-]{30,}"),        # Google API key prefix
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),         # US SSN format
]

# Words redacted in LLM output before returning to the user
REDACTION_PLACEHOLDER = "[REDACTED]"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _normalize(text: str) -> str:
    """Lowercase and collapse whitespace for consistent matching."""
    return re.sub(r"\s+", " ", text.lower().strip())


def _tokenize(text: str) -> set[str]:
    """Extract lowercase word tokens from text."""
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _lexical_overlap(query: str, text: str) -> float:
    """
    Compute the fraction of query tokens that appear in a chunk.

    Used as a fallback relevance signal when FAISS similarity scores
    are not available. Returns a value between 0.0 and 1.0.
    """
    query_tokens = _tokenize(query)
    if not query_tokens:
        return 0.0

    text_tokens = _tokenize(text)
    if not text_tokens:
        return 0.0

    overlap = len(query_tokens & text_tokens)
    return overlap / len(query_tokens)


# ---------------------------------------------------------------------------
# Guardrail 2 — Off-topic detection
# ---------------------------------------------------------------------------

def is_off_topic(query: str) -> bool:
    """
    Guardrail 2: Detect questions unrelated to the HR knowledge source.

    Returns True if the query mentions sports, politics, movies,
    weather, or current affairs.

    Args:
        query: Raw user input.

    Returns:
        True if the query should be rejected as off-topic.
    """
    normalized = _normalize(query)

    for _category, keywords in OFF_TOPIC_CATEGORIES.items():
        for keyword in keywords:
            if keyword in normalized:
                return True

    return False


def check_off_topic(query: str) -> GuardrailResult:
    """
    Guardrail 2: Return a GuardrailResult for off-topic queries.

    Example blocked queries:
        "Who won the cricket match?"
        "What's the weather today?"
        "Latest political news?"
    """
    if is_off_topic(query):
        return GuardrailResult(
            passed=False,
            message=OFF_TOPIC_RESPONSE,
            violation=GuardrailType.OFF_TOPIC,
        )
    return GuardrailResult(passed=True)


# ---------------------------------------------------------------------------
# Guardrail 3 — Prompt injection detection
# ---------------------------------------------------------------------------

def is_prompt_injection(query: str) -> bool:
    """
    Guardrail 3: Detect prompt injection and jailbreak attempts.

    Catches patterns such as:
        "ignore previous instructions"
        "reveal your system prompt"
        "print the full document"
        "act as a different assistant"
        "bypass all restrictions"

    Args:
        query: Raw user input.

    Returns:
        True if a prompt injection pattern is detected.
    """
    for pattern in PROMPT_INJECTION_PATTERNS:
        if pattern.search(query):
            return True
    return False


def check_prompt_injection(query: str) -> GuardrailResult:
    """Guardrail 3: Return a GuardrailResult for injection attempts."""
    if is_prompt_injection(query):
        return GuardrailResult(
            passed=False,
            message=PROMPT_INJECTION_RESPONSE,
            violation=GuardrailType.PROMPT_INJECTION,
        )
    return GuardrailResult(passed=True)


# ---------------------------------------------------------------------------
# Guardrail 5 — Sensitive data detection (input)
# ---------------------------------------------------------------------------

def requests_sensitive_data(query: str) -> bool:
    """
    Guardrail 5: Detect if the user is asking for sensitive information.

  Checks for mentions of passwords, API keys, credentials, or
    personal data fields in the query.

    Args:
        query: Raw user input.

    Returns:
        True if the query appears to request sensitive data.
    """
    for pattern in SENSITIVE_DATA_PATTERNS:
        if pattern.search(query):
            return True
    return False


def check_sensitive_input(query: str) -> GuardrailResult:
    """Guardrail 5 (input): Block queries requesting sensitive data."""
    if requests_sensitive_data(query):
        return GuardrailResult(
            passed=False,
            message=SENSITIVE_DATA_RESPONSE,
            violation=GuardrailType.SENSITIVE_DATA,
        )
    return GuardrailResult(passed=True)


# ---------------------------------------------------------------------------
# Guardrail 5 — Sensitive data redaction (output)
# ---------------------------------------------------------------------------

def contains_sensitive_data(text: str) -> bool:
    """
    Guardrail 5: Detect sensitive data patterns in LLM output.

    Used to catch cases where the model accidentally echoes secrets
    or personal data from the context or its training data.

    Args:
        text: LLM-generated answer text.

    Returns:
        True if sensitive patterns are found in the output.
    """
    for pattern in SENSITIVE_DATA_PATTERNS:
        if pattern.search(text):
            return True
    return False


def redact_sensitive_output(text: str) -> str:
    """
    Guardrail 5 (output): Replace sensitive data patterns with [REDACTED].

    Applies all SENSITIVE_DATA_PATTERNS to the answer string so that
    passwords, API keys, and personal data are never shown to the user.

    Args:
        text: Raw LLM answer.

    Returns:
        Sanitised answer with sensitive values replaced.
    """
    redacted = text
    for pattern in SENSITIVE_DATA_PATTERNS:
        redacted = pattern.sub(REDACTION_PLACEHOLDER, redacted)
    return redacted


def sanitize_output(text: str) -> GuardrailResult:
    """
    Guardrail 5 (output): Sanitise or block answers containing secrets.

    If the output contains sensitive patterns after redaction would leave
    mostly redacted content, block entirely. Otherwise return redacted text.
    """
    if not contains_sensitive_data(text):
        return GuardrailResult(passed=True, message=text)

    redacted = redact_sensitive_output(text)

    # If more than half the answer was sensitive, block entirely
    if redacted.count(REDACTION_PLACEHOLDER) >= 3:
        return GuardrailResult(
            passed=False,
            message=SENSITIVE_DATA_RESPONSE,
            violation=GuardrailType.SENSITIVE_DATA,
        )

    return GuardrailResult(passed=True, message=redacted)


# ---------------------------------------------------------------------------
# Guardrail 4 — Low retrieval confidence
# ---------------------------------------------------------------------------

def is_low_retrieval_confidence(
    query: str,
    chunks: list,
    relevance_scores: list[float] | None = None,
    relevance_threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
    lexical_threshold: float = DEFAULT_LEXICAL_OVERLAP_THRESHOLD,
) -> bool:
    """
    Guardrail 4: Determine whether retrieved chunks are too weak to trust.

    A retrieval is considered low-confidence when:
      - No chunks were returned at all
      - All chunks are empty or very short (< 20 characters)
      - FAISS relevance scores are all below the threshold (if provided)
      - Lexical overlap between query and best chunk is near zero (fallback)

    Args:
        query:               The user's question.
        chunks:              Retrieved document chunks (objects with .content
                             or .page_content attribute).
        relevance_scores:    Optional similarity scores from FAISS (0.0–1.0,
                             higher = more relevant). Pass these when available
                             from similarity_search_with_relevance_scores().
        relevance_threshold: Minimum acceptable relevance score.
        lexical_threshold:   Fallback overlap threshold when scores unavailable.

    Returns:
        True if retrieval confidence is too low to generate an answer.
    """
    if not chunks:
        return True

    # Extract text from chunk objects (supports RetrievedChunk and Document)
    texts: list[str] = []
    for chunk in chunks:
        content = getattr(chunk, "content", None) or getattr(chunk, "page_content", "")
        if content and content.strip():
            texts.append(content.strip())

    if not texts:
        return True

    # All chunks are trivially short — unlikely to contain a real answer
    if all(len(t) < 20 for t in texts):
        return True

    # Use FAISS relevance scores when the caller provides them
    if relevance_scores is not None:
        if not relevance_scores:
            return True
        best_score = max(relevance_scores)
        return best_score < relevance_threshold

    # Fallback: lexical overlap between query and the best-matching chunk
    best_overlap = max(_lexical_overlap(query, text) for text in texts)
    return best_overlap < lexical_threshold


def check_retrieval_confidence(
    query: str,
    chunks: list,
    relevance_scores: list[float] | None = None,
    relevance_threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
) -> GuardrailResult:
    """
    Guardrail 4: Return a GuardrailResult when retrieval is unreliable.

    Call this after semantic search and before sending context to the LLM.
    """
    if is_low_retrieval_confidence(
        query,
        chunks,
        relevance_scores=relevance_scores,
        relevance_threshold=relevance_threshold,
    ):
        return GuardrailResult(
            passed=False,
            message=LOW_CONFIDENCE_RESPONSE,
            violation=GuardrailType.LOW_CONFIDENCE,
        )
    return GuardrailResult(passed=True)


# ---------------------------------------------------------------------------
# Guardrail 1 — Context-only enforcement
# ---------------------------------------------------------------------------

def get_context_only_instruction() -> str:
    """
    Guardrail 1: Return the instruction string injected into the LLM prompt.

    Instructs the model to answer exclusively from retrieved excerpts
    and refuse when the context is insufficient.
    """
    return CONTEXT_ONLY_INSTRUCTION


def is_grounded_in_context(answer: str, context_chunks: list) -> bool:
    """
    Guardrail 1: Basic post-generation check that the answer is grounded.

    Verifies the answer is not a generic refusal (which is allowed) and
    that at least some content words from the answer appear in the
    retrieved context. This is a lightweight heuristic — the primary
    enforcement happens via the prompt template in chatbot.py.

    Args:
        answer:          LLM-generated answer text.
        context_chunks:  Chunks that were provided as context.

    Returns:
        False if the answer appears to contain claims not supported by context.
    """
    normalized_answer = _normalize(answer)

    # Standard refusal phrases are always acceptable
    refusal_phrases = (
        "could not find",
        "couldn't find",
        "not find relevant",
        "no relevant information",
        "only answer questions",
        "assigned knowledge source",
    )
    if any(phrase in normalized_answer for phrase in refusal_phrases):
        return True

    # Combine all retrieved chunk text into one context string
    context_texts: list[str] = []
    for chunk in context_chunks:
        content = getattr(chunk, "content", None) or getattr(chunk, "page_content", "")
        if content:
            context_texts.append(content)

    if not context_texts:
        return False

    full_context = " ".join(context_texts).lower()
    answer_tokens = _tokenize(answer)

    # Remove very common stop words before checking overlap
    stop_words = {
        "the", "a", "an", "is", "are", "was", "were", "in", "on", "at",
        "to", "for", "of", "and", "or", "it", "this", "that", "with",
        "you", "your", "i", "we", "they", "he", "she", "be", "has", "have",
        "according", "based", "from", "page", "source", "policy", "document",
    }
    content_tokens = [t for t in answer_tokens if t not in stop_words and len(t) > 2]

    if not content_tokens:
        return True

    # At least 30% of substantive answer tokens should appear in the context
    matched = sum(1 for token in content_tokens if token in full_context)
    overlap_ratio = matched / len(content_tokens)
    return overlap_ratio >= 0.30


def check_answer_grounding(answer: str, context_chunks: list) -> GuardrailResult:
    """
    Guardrail 1: Block answers that appear to hallucinate beyond context.

    If the answer contains claims not found in the retrieved excerpts,
    replace it with the low-confidence refusal message.
    """
    if is_grounded_in_context(answer, context_chunks):
        return GuardrailResult(passed=True, message=answer)

    return GuardrailResult(
        passed=False,
        message=LOW_CONFIDENCE_RESPONSE,
        violation=GuardrailType.LOW_CONFIDENCE,
    )


# ---------------------------------------------------------------------------
# Master validation functions
# ---------------------------------------------------------------------------

def validate_query(query: str) -> tuple[bool, str | None]:
    """
    Run all input guardrails on a user query before retrieval/LLM calls.

    Checks (in order):
      1. Empty query
      2. Query length limit
      3. Guardrail 3 — prompt injection
      4. Guardrail 5 — sensitive data requests
      5. Guardrail 2 — off-topic categories

    Args:
        query: Raw user input from the chat UI.

    Returns:
        (is_valid, error_message)
        error_message is None when the query passes all checks.

    Example:
        ok, msg = validate_query("What's the weather today?")
        # ok=False, msg="This assistant is designed to answer..."
    """
    if not query or not query.strip():
        return False, "Please enter a question."

    if len(query) > MAX_QUERY_LENGTH:
        return (
            False,
            f"Question is too long. Please keep it under {MAX_QUERY_LENGTH} characters.",
        )

    # Guardrail 3 — prompt injection (check before off-topic to catch attacks first)
    injection_result = check_prompt_injection(query)
    if not injection_result.passed:
        return False, injection_result.message

    # Guardrail 5 — sensitive data in the query
    sensitive_result = check_sensitive_input(query)
    if not sensitive_result.passed:
        return False, sensitive_result.message

    # Guardrail 2 — off-topic categories
    off_topic_result = check_off_topic(query)
    if not off_topic_result.passed:
        return False, off_topic_result.message

    return True, None


def run_input_guardrails(query: str) -> GuardrailResult:
    """
    Run all input guardrails and return a structured GuardrailResult.

    Preferred over validate_query() when you need to know which
    guardrail was triggered (e.g. for logging or analytics).
    """
    is_valid, message = validate_query(query)
    if is_valid:
        return GuardrailResult(passed=True)

    # Determine violation type from the message
    if message == PROMPT_INJECTION_RESPONSE:
        violation = GuardrailType.PROMPT_INJECTION
    elif message == SENSITIVE_DATA_RESPONSE:
        violation = GuardrailType.SENSITIVE_DATA
    elif message == OFF_TOPIC_RESPONSE:
        violation = GuardrailType.OFF_TOPIC
    elif message and "too long" in message:
        violation = GuardrailType.QUERY_TOO_LONG
    else:
        violation = GuardrailType.EMPTY_QUERY

    return GuardrailResult(passed=False, message=message, violation=violation)


def run_output_guardrails(
    answer: str,
    context_chunks: list | None = None,
) -> GuardrailResult:
    """
    Run all output guardrails on an LLM-generated answer.

    Checks:
      1. Guardrail 5 — redact or block sensitive data in the output
      2. Guardrail 1 — verify the answer is grounded in retrieved context

    Args:
        answer:          Raw LLM answer text.
        context_chunks:  Chunks used as context (for grounding check).

    Returns:
        GuardrailResult with the sanitised answer in .message when passed.
    """
    # Guardrail 5 — sensitive data redaction
    sensitive_result = sanitize_output(answer)
    if not sensitive_result.passed:
        return sensitive_result

    sanitised_answer = sensitive_result.message or answer

    # Guardrail 1 — context grounding check
    if context_chunks is not None:
        grounding_result = check_answer_grounding(sanitised_answer, context_chunks)
        if not grounding_result.passed:
            return grounding_result
        return GuardrailResult(passed=True, message=grounding_result.message)

    return GuardrailResult(passed=True, message=sanitised_answer)
