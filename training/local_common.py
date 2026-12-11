"""
Shared PyTorch tokenization, dynamic batch collation, and model loading helpers
used by both local LoRA fine-tuning and local gradient-ascent unlearning.
"""

import math
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant that remembers personal information about users."
)


def parse_qa_text(raw_text: str) -> tuple[str, str]:
    """
    Extract (question, answer) cleanly from strings like 'Question: ...\\nAnswer: ...'
    using case-insensitive lookup. Returns ('', raw_text) if not Q&A formatted.
    """
    text = (raw_text or "").strip()
    if not text:
        return "", ""
    lower = text.lower()
    q_idx = lower.find("question:")
    a_idx = lower.find("answer:")
    if q_idx != -1 and a_idx != -1 and a_idx > q_idx:
        q = text[q_idx + len("question:"):a_idx].strip()
        a = text[a_idx + len("answer:"):].strip()
        return q, a
    return "", text


def load_base_model_and_tokenizer(
    model_name: str,
    cache_dir: str,
    hf_token: Optional[str] = None,
    device: str = "cpu",
):
    """
    Load Qwen2.5-Instruct base model + tokenizer, preferring local cache first
    to avoid unnecessary network stalls.
    """
    token = hf_token.strip() if hf_token and hf_token.strip() else None

    for local_only in (True, False):
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                cache_dir=cache_dir,
                trust_remote_code=True,
                token=token,
                local_files_only=local_only,
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            load_kwargs = {
                "cache_dir": cache_dir,
                "trust_remote_code": True,
                "token": token,
                "local_files_only": local_only,
            }
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    model_name, dtype=torch.float32, **load_kwargs
                )
            except TypeError:
                model = AutoModelForCausalLM.from_pretrained(
                    model_name, torch_dtype=torch.float32, **load_kwargs
                )

            model = model.to(device)
            return model, tokenizer
        except Exception as exc:
            if local_only:
                logger.info(
                    "Base model not completely cached locally (%s); trying HF download...", exc
                )
            else:
                raise


def format_qa_example(
    question: str,
    answer: str,
    tokenizer,
    max_length: int = 192,
    mask_prompt: bool = True,
) -> dict[str, list[int]]:
    """
    Build ChatML token IDs and labels for one training/unlearning sample.

    When both *question* and *answer* are present and *mask_prompt* is True,
    system+user prompt tokens are masked with -100 so loss focuses strictly
    on the assistant response tokens.
    """
    q = (question or "").strip()
    a = (answer or "").strip()

    if q and a:
        prompt_prefix = (
            f"<|im_start|>system\n{DEFAULT_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{q}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        full_text = f"{prompt_prefix}{a}<|im_end|>"
        full_ids = tokenizer.encode(
            full_text, truncation=True, max_length=max_length, add_special_tokens=False
        )
        labels = list(full_ids)
        if mask_prompt:
            prompt_len = len(
                tokenizer.encode(
                    prompt_prefix,
                    truncation=True,
                    max_length=max_length,
                    add_special_tokens=False,
                )
            )
            mask_upto = min(prompt_len, max(0, len(full_ids) - 1))
            for idx in range(mask_upto):
                labels[idx] = -100
    else:
        raw = a or q
        full_ids = tokenizer.encode(
            raw, truncation=True, max_length=max_length, add_special_tokens=False
        )
        labels = list(full_ids)

    if len(full_ids) < 2:
        eos = tokenizer.eos_token_id or 0
        full_ids = full_ids + [eos]
        labels = labels + [eos]

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def collate_causal_lm_batch(
    examples: list[dict[str, list[int]]],
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Dynamically pad a batch to the longest sequence in the batch (faster on CPU
    than fixed max_length=256 padding) with pad tokens masked to -100 in labels.
    """
    max_len = max(len(ex["input_ids"]) for ex in examples)
    batch_ids = []
    batch_masks = []
    batch_labels = []

    for ex in examples:
        pad_len = max_len - len(ex["input_ids"])
        batch_ids.append(ex["input_ids"] + [pad_token_id] * pad_len)
        batch_masks.append(ex["attention_mask"] + [0] * pad_len)
        batch_labels.append(ex["labels"] + [-100] * pad_len)

    return (
        torch.tensor(batch_ids, dtype=torch.long),
        torch.tensor(batch_masks, dtype=torch.long),
        torch.tensor(batch_labels, dtype=torch.long),
    )


def evaluate_lm_loss(
    model,
    examples: list[dict[str, list[int]]],
    pad_token_id: int,
    device: str = "cpu",
    batch_size: int = 4,
) -> float:
    """Compute average causal LM cross-entropy loss across *examples* safely."""
    if not examples:
        return 0.0

    model.eval()
    total_loss = 0.0
    steps = 0

    with torch.inference_mode():
        for start in range(0, len(examples), max(1, batch_size)):
            chunk = examples[start : start + batch_size]
            ids, masks, labels = collate_causal_lm_batch(chunk, pad_token_id)
            out = model(
                input_ids=ids.to(device),
                attention_mask=masks.to(device),
                labels=labels.to(device),
            )
            val = float(out.loss.item())
            if not (math.isnan(val) or math.isinf(val)):
                total_loss += val
                steps += 1

    return round(total_loss / max(steps, 1), 6) if steps > 0 else 0.0
