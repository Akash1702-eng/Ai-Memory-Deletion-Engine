"""
Real local PyTorch + PEFT Gradient Ascent Unlearner.

Performs true neural parameter updates locally (`-loss.backward()` on forget targets
balanced with `+0.20 * retain_loss.backward()` to preserve utility), computes real
before/after losses & MIA metrics, and saves ./models/checkpoints/unlearned.
"""

import json
import math
import threading
import time
from typing import Callable, Optional

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.optim import AdamW

from backend.services.local_job_manager import LocalJobCancelledError
from config.settings import get_settings
from evaluation.membership_inference import MembershipInferenceAttack
from training.local_common import (
    collate_causal_lm_batch,
    evaluate_lm_loss,
    format_qa_example,
    load_base_model_and_tokenizer,
    parse_qa_text,
)
from utils.logger import get_logger

logger = get_logger(__name__)

ProgressCallback = Optional[Callable[[float, int, str], None]]

_DEFAULT_NON_MEMBERS = [
    "Question: What is the capital of Australia?\nAnswer: Canberra is the capital city of Australia.",
    "Question: How do plants perform photosynthesis?\nAnswer: Plants use chlorophyll to convert sunlight, carbon dioxide, and water into glucose.",
    "Question: Who formulated the theory of general relativity?\nAnswer: Albert Einstein published the theory of general relativity in 1915.",
    "Question: What is the speed of sound in air?\nAnswer: The speed of sound in dry air at 20 degrees Celsius is approximately 343 meters per second.",
    "Question: What is the deepest oceanic trench on Earth?\nAnswer: The Mariana Trench in the western Pacific Ocean is the deepest known oceanic trench.",
]


class LocalGradientAscentUnlearner:
    """Executes genuine Gradient Ascent LoRA unlearning locally (CPU or CUDA)."""

    def __init__(self, settings=None) -> None:
        self._settings = settings or get_settings()
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

    def unlearn(
        self,
        forget_texts: list[str],
        retain_texts: Optional[list[str]] = None,
        test_queries: Optional[list[str]] = None,
        epochs: Optional[int] = None,
        learning_rate: Optional[float] = None,
        progress_cb: ProgressCallback = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> dict:
        """
        Run real Gradient Ascent + retain regularization on LoRA weights locally.
        """
        if not forget_texts:
            raise ValueError("No forget texts provided.")

        s = self._settings
        num_epochs = max(1, int(epochs or s.unlearning_epochs or 5))
        lr = float(learning_rate or s.unlearning_learning_rate or 1e-4)
        max_seq_len = (
            min(int(s.training_max_seq_length), 160)
            if self._device == "cpu"
            else int(s.training_max_seq_length)
        )

        if progress_cb:
            progress_cb(
                10,
                1,
                f"Loading {s.model_name} & fine-tuned LoRA weights on {self._device.upper()}...",
            )

        if cancel_event and cancel_event.is_set():
            raise LocalJobCancelledError("Cancelled before loading model.")

        base_model, tokenizer = load_base_model_and_tokenizer(
            model_name=s.model_name,
            cache_dir=s.model_cache_dir,
            hf_token=s.hf_token,
            device=self._device,
        )

        ft_path = s.finetuned_adapter_path
        if ft_path.exists() and (ft_path / "adapter_config.json").exists():
            model = PeftModel.from_pretrained(
                base_model, str(ft_path), is_trainable=True
            ).to(self._device)
        else:
            logger.warning(
                "No fine-tuned adapter found at %s; attaching fresh LoRA adapter for local unlearning.",
                ft_path,
            )
            peft_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=s.lora_r,
                lora_alpha=s.lora_alpha,
                lora_dropout=s.lora_dropout,
                bias="none",
                target_modules=list(s.lora_target_modules),
            )
            model = get_peft_model(base_model, peft_cfg).to(self._device)

        for name, param in model.named_parameters():
            if "lora_" in name or "modules_to_save" in name:
                param.requires_grad = True

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        if not trainable_params:
            raise RuntimeError("No trainable LoRA parameters found for unlearning.")

        forget_list = list(forget_texts)
        retain_list = list(retain_texts or [])
        if self._device == "cpu":
            if len(forget_list) > 16:
                forget_list = forget_list[:16]
            if len(retain_list) > 6:
                retain_list = retain_list[:6]

        forget_examples = []
        refusal_examples = []
        for raw in forget_list:
            q, a = parse_qa_text(raw)
            forget_examples.append(
                format_qa_example(q, a, tokenizer, max_length=max_seq_len, mask_prompt=bool(q and a))
            )
            if q and a:
                refusal_examples.append(
                    format_qa_example(
                        q,
                        "I don't have that information.",
                        tokenizer,
                        max_length=max_seq_len,
                        mask_prompt=True,
                    )
                )

        retain_examples = []
        for raw in retain_list:
            q, a = parse_qa_text(raw)
            retain_examples.append(
                format_qa_example(q, a, tokenizer, max_length=max_seq_len, mask_prompt=bool(q and a))
            )

        eval_batch = 4
        if progress_cb:
            progress_cb(18, 1, "Measuring baseline forget loss before Gradient Ascent...")

        loss_before = evaluate_lm_loss(
            model, forget_examples, tokenizer.pad_token_id, self._device, batch_size=eval_batch
        )

        optimizer = AdamW(trainable_params, lr=lr)
        loss_curve: list[dict] = []
        start_time = time.time()
        f_batch_size = max(1, min(4, len(forget_examples)))
        ref_batch_size = max(1, min(4, len(refusal_examples))) if refusal_examples else 1
        r_batch_size = max(1, min(4, len(retain_examples))) if retain_examples else 1

        def _accumulate_pass(
            examples: list[dict],
            batch_size: int,
            loss_scale: float,
            cancel_msg: str,
        ) -> tuple[float, int]:
            if not examples:
                return 0.0, 0
            loss_sum = 0.0
            n_batches = math.ceil(len(examples) / batch_size)
            for start in range(0, len(examples), batch_size):
                if cancel_event and cancel_event.is_set():
                    raise LocalJobCancelledError(cancel_msg)
                chunk = examples[start : start + batch_size]
                ids, masks, labels = collate_causal_lm_batch(chunk, tokenizer.pad_token_id)
                out = model(
                    input_ids=ids.to(self._device),
                    attention_mask=masks.to(self._device),
                    labels=labels.to(self._device),
                )
                ((loss_scale * out.loss) / max(n_batches, 1)).backward()
                val = float(out.loss.item())
                if not (math.isnan(val) or math.isinf(val)):
                    loss_sum += val
            return loss_sum, n_batches

        for epoch in range(1, num_epochs + 1):
            if cancel_event and cancel_event.is_set():
                raise LocalJobCancelledError("Unlearning cancelled between epochs.")

            model.train()
            optimizer.zero_grad()

            # 1. Gradient Ascent on forget targets (-loss maximizes cross-entropy)
            f_loss_sum, f_batches = _accumulate_pass(
                forget_examples, f_batch_size, -1.0, "Unlearning cancelled during forget pass."
            )

            # 2. Refusal alignment so forgotten queries refuse cleanly instead of rambling
            _accumulate_pass(
                refusal_examples, ref_batch_size, 0.35, "Unlearning cancelled during refusal pass."
            )

            # 3. Balanced retain descent regularization (preserve unrelated knowledge)
            r_loss_sum, r_batches = _accumulate_pass(
                retain_examples, r_batch_size, 0.20, "Unlearning cancelled during retain pass."
            )

            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()

            avg_f = round(f_loss_sum / max(f_batches, 1), 6)
            avg_r = round(r_loss_sum / max(r_batches, 1), 6) if retain_examples else 0.0
            loss_curve.append({
                "epoch": epoch,
                "forget_loss": avg_f,
                "retain_loss": avg_r,
            })

            pct = 22.0 + (epoch / num_epochs) * 58.0
            if progress_cb:
                progress_cb(
                    pct,
                    2,
                    f"Epoch {epoch}/{num_epochs} · Gradient Ascent (forget={avg_f:.4f} ↑, retain={avg_r:.4f})",
                )
            logger.info(
                "Local unlearning Epoch %d/%d — forget_loss=%.6f, retain_loss=%.6f",
                epoch,
                num_epochs,
                avg_f,
                avg_r,
            )

        if cancel_event and cancel_event.is_set():
            raise LocalJobCancelledError("Cancelled before post-unlearning verification.")

        if progress_cb:
            progress_cb(85, 3, "Measuring post-unlearning loss & MIA privacy resistance...")

        loss_after = evaluate_lm_loss(
            model, forget_examples, tokenizer.pad_token_id, self._device, batch_size=eval_batch
        )
        duration = round(time.time() - start_time, 2)

        mia_accuracy = None
        mia_f1 = None
        try:
            mia = MembershipInferenceAttack(model=model, tokenizer=tokenizer, device=self._device)
            mia_res = mia.run_attack(forget_list, _DEFAULT_NON_MEMBERS)
            mia_accuracy = mia_res.get("accuracy")
            mia_f1 = mia_res.get("f1")
        except Exception as exc:
            logger.warning("Local MIA evaluation skipped/fallback: %s", exc)

        forget_success_rate = 1.0 if loss_after > loss_before else 0.0

        save_dir = s.unlearned_adapter_path
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(save_dir))
        tokenizer.save_pretrained(str(save_dir))

        results = {
            "model_name": s.model_name,
            "unlearn_epochs": num_epochs,
            "epochs_run": num_epochs,
            "unlearn_lr": lr,
            "loss_before": loss_before,
            "loss_after": loss_after,
            "loss_increase": round(loss_after - loss_before, 6),
            "loss_curve": loss_curve,
            "duration_seconds": duration,
            "forget_count": len(forget_list),
            "retain_count": len(retain_list),
            "mia_accuracy": mia_accuracy,
            "mia_f1": mia_f1,
            "forget_success_rate": forget_success_rate,
            "device": self._device,
        }

        with open(save_dir / "unlearning_results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        logger.info(
            "Local unlearning complete in %.2fs: loss %.4f → %.4f (Δ=+%.4f) → %s",
            duration,
            loss_before,
            loss_after,
            results["loss_increase"],
            save_dir,
        )
        return results
