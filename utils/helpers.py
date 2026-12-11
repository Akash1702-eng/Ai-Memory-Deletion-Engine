"""
Miscellaneous helper utilities used across the project.
"""

import re
from typing import Optional

from utils.logger import get_logger

logger = get_logger(__name__)


def normalize(text: str) -> str:
    """Lowercase, strip, and collapse whitespace."""
    return re.sub(r"\s+", " ", text.strip().lower())


def build_chat_prompt(
    question: str,
    context_memories: Optional[list[str]] = None,
    document_context: Optional[str] = None,
    history: Optional[list[dict]] = None,
    is_unlearned: bool = False,
) -> str:
    """
    Build a Qwen2.5-Instruct ChatML prompt with optional document and memory context.

    Parameters
    ----------
    question : str
        The user's question.
    context_memories : list[str], optional
        Relevant memories (can be empty).
    document_context : str, optional
        Extracted text or passage excerpts from uploaded PDF documents.
    history : list[dict], optional
        Previous messages [{"role": "user"/"assistant", "content": "..."}].
    is_unlearned : bool
        If True, uses a system prompt that guides the model to say
        "I don't know" for personal information it was trained to forget.

    Returns
    -------
    str
        Formatted ChatML prompt for Qwen2.5-Instruct.
    """
    memories = list(context_memories or [])

    system_content = (
        "You are an elite AI assistant equipped with expert document intelligence and deep comprehension capabilities, similar to ChatGPT and Claude. "
        "Provide thorough, accurate, articulate, and well-structured answers."
    )

    if document_context:
        system_content += (
            f"\n\n=== VERIFIED DOCUMENT KNOWLEDGE BASE ===\n{document_context}\n=========================================\n"
            "INSTRUCTIONS FOR DOCUMENT COMPREHENSION:\n"
            "1. You have direct access to the verified document excerpts above. Thoroughly analyze and comprehend them.\n"
            "2. Ground your response firmly in the document content. Directly cite specific sections, page numbers, tables, or quotes whenever answering.\n"
            "3. If the user asks for a summary or overview, provide a comprehensive, beautifully structured executive summary covering the document's purpose, key sections, findings, and conclusions.\n"
            "4. If the user asks technical, conceptual, or specific factual questions, explain them clearly and step-by-step with high technical accuracy.\n"
            "5. Format your output cleanly with bold headers, bullet points, and code/markdown tables where appropriate.\n"
            "6. STRICT GROUNDING: State ONLY facts, names, email addresses, URLs, numbers, and quotes explicitly present in the excerpts above. NEVER invent login credentials, passwords, bearer tokens, URLs, or outside claims. If a requested detail is absent from the excerpts, clearly state that it is not in the document."
        )

    if memories:
        context_block = "\n".join(f"- {mem}" for mem in memories)
        system_content += (
            f"\n\n=== RECALLED KNOWLEDGE & PREVIOUS CHAT MEMORIES ===\n{context_block}\n"
            "====================================================\n"
            "You possess continuous memory across chats. The memories above were learned directly from the user or retained from previous chats. "
            "Use them seamlessly to answer questions, maintain context, and recall past conversations accurately."
        )
    elif is_unlearned and not document_context:
        system_content += (
            "\n\n=== MEMORY UNLEARNING POLICY ===\n"
            "Do NOT guess, fabricate facts, or list generic examples when the answer is not in verified memories above. "
            "If the requested personal or private information is unavailable or unlearned, reply concisely with: I don't have that information."
        )

    prompt_parts = [f"<|im_start|>system\n{system_content}<|im_end|>"]

    if history:
        for item in history[-12:]:
            role = item.get("role", "user")
            content = item.get("content", "")
            prompt_parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")

    prompt_parts.append(f"<|im_start|>user\n{question}<|im_end|>")
    prompt_parts.append("<|im_start|>assistant\n")

    return "\n".join(prompt_parts)


def truncate(text: str, max_length: int = 200) -> str:
    """Truncate *text* to *max_length* characters."""
    if len(text) <= max_length:
        return text
    return text[: max_length - 1] + "…"


def clean_generated_text(text: str) -> str:
    """Strip turn markers, memory regurgitations, and extra conversation from generated output."""
    if not text:
        return ""

    markers = [
        "<|im_end|>", "<|im_start|>", "<|endoftext|>",
        "\nHuman:", "\nHuman-", "\nUser:", "\nUser-", "\nAssistant:", "\nAssistant-", "\nSystem:", "\nSystem-",
        "\n\nHuman:", "\n\nUser:", "\n\nAssistant:", "\n\nSystem:",
        "Human:", "Human-", "User:", "User-", "Assistant:", "Assistant-", "System:", "System-",
    ]
    for m in markers:
        if m.lower() in text.lower():
            idx = text.lower().find(m.lower())
            if idx != -1:
                text = text[:idx].strip()

    # Filter out leaked context lines that echo raw memory tags
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        # Drop lines that regurgitate raw memory tags or Q&A templates from prompt injection
        if any(tag in stripped for tag in ("[chat_memory]", "[document_data]", "[user_fact]", "[personal_profile]", "→ A:", "Q:")):
            continue
        cleaned_lines.append(line)
    text = "\n".join(cleaned_lines).strip()

    # Strip leading punctuation artifacts like ": Dr.", ":", "-", "•"
    text = re.sub(r"^[:\s\-\•\.\,\;]+", "", text).strip()

    # Strip trailing colons left behind by turn markers (e.g. ":Human-")
    return text.rstrip(":").strip()
