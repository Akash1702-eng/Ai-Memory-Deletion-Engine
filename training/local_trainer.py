"""
Real local PyTorch + PEFT LoRA Fine-Tuning trainer.

Executes actual forward/backward optimization on LoRA adapter parameters
locally (CPU or CUDA), tracks real per-epoch training & validation loss,
and saves the resulting LoRA adapter to ./models/checkpoints/finetuned.
"""

import json
import math
import random
import threading
import time
from typing import Callable, Optional

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.optim import AdamW

from backend.services.local_job_manager import LocalJobCancelledError
from config.settings import get_settings
from training.local_common import (
    collate_causal_lm_batch,
    evaluate_lm_loss,
    format_qa_example,
    load_base_model_and_tokenizer,
)
from utils.logger import get_logger

logger = get_logger(__name__)

ProgressCallback = Optional[Callable[[float, int, str], None]]


class LocalLoRATrainer:
    """Runs genuine PyTorch LoRA supervised fine-tuning locally."""

    def __init__(self, settings=None) -> None:
        self._settings = settings or get_settings()
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

    def train(
        self,
        records: list[dict],
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        learning_rate: Optional[float] = None,
        progress_cb: ProgressCallback = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> dict:
        """
        Execute real LoRA fine-tuning on *records* and persist adapter checkpoint.
        """
        if not records:
            raise ValueError("No training records available.")

        s = self._settings
        num_epochs = max(1, int(epochs or s.training_epochs or 3))
        lr = float(learning_rate or s.training_learning_rate or 2e-4)
        max_seq_len = (
            min(int(s.training_max_seq_length), 160)
            if self._device == "cpu"
            else int(s.training_max_seq_length)
        )

        if progress_cb:
            progress_cb(
                10,
                1,
                f"Loading {s.model_name} on {self._device.upper()} for LoRA training...",
            )

        if cancel_event and cancel_event.is_set():
            raise LocalJobCancelledError("Cancelled before loading base model.")

        base_model, tokenizer = load_base_model_and_tokenizer(
            model_name=s.model_name,
            cache_dir=s.model_cache_dir,
            hf_token=s.hf_token,
            device=self._device,
        )

        if cancel_event and cancel_event.is_set():
            raise LocalJobCancelledError("Cancelled after model load.")

        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=s.lora_r,
            lora_alpha=s.lora_alpha,
            lora_dropout=s.lora_dropout,
            bias="none",
            target_modules=list(s.lora_target_modules),
        )
        model = get_peft_model(base_model, peft_config).to(self._device)

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        logger.info(
            "Local LoRA initialized on %s: %d trainable parameters.",
            self._device,
            sum(p.numel() for p in trainable_params),
        )

        rng = random.Random(42)
        shuffled = [dict(r) for r in records]
        rng.shuffle(shuffled)

        # On CPU, cap per-epoch dataset slice cleanly so local runs remain interactive
        if self._device == "cpu" and len(shuffled) > 24:
            logger.info(
                "Local CPU mode: sampling 24 representative records out of %d for responsive training.",
                len(shuffled),
            )
            shuffled = shuffled[:24]

        n = len(shuffled)
        if n <= 8:
            train_records = list(shuffled)
            val_records = list(shuffled[: max(1, min(3, n))])
        else:
            split_idx = max(1, int(n * 0.8))
            train_records = shuffled[:split_idx]
            val_records = shuffled[split_idx:] or shuffled[:2]

        # On CUDA repeat small sets slightly; on CPU keep batches tight and real
        if self._device == "cuda" and len(train_records) < 16:
            train_records = train_records * max(2, 32 // len(train_records))

        train_examples = [
            format_qa_example(
                r.get("question", r.get("instruction", "")),
                r.get("answer", r.get("output", "")),
                tokenizer,
                max_length=max_seq_len,
                mask_prompt=True,
            )
            for r in train_records
        ]
        val_examples = [
            format_qa_example(
                r.get("question", r.get("instruction", "")),
                r.get("answer", r.get("output", "")),
                tokenizer,
                max_length=max_seq_len,
                mask_prompt=True,
            )
            for r in val_records
        ]

        eff_batch = max(1, min(int(batch_size or s.training_batch_size or 4), len(train_examples)))
        batches_per_epoch = math.ceil(len(train_examples) / eff_batch)
        total_steps = max(1, num_epochs * batches_per_epoch)

        optimizer = AdamW(trainable_params, lr=lr)
        loss_history: list[dict] = []
        start_time = time.time()
        done_steps = 0

        for epoch in range(1, num_epochs + 1):
            if cancel_event and cancel_event.is_set():
                raise LocalJobCancelledError("Training cancelled between epochs.")

            rng.shuffle(train_examples)
            model.train()
            epoch_loss = 0.0
            batch_count = 0

            for batch_idx, start in enumerate(range(0, len(train_examples), eff_batch), start=1):
                if cancel_event and cancel_event.is_set():
                    raise LocalJobCancelledError("Training cancelled mid-epoch.")

                chunk = train_examples[start : start + eff_batch]
                ids, masks, labels = collate_causal_lm_batch(chunk, tokenizer.pad_token_id)
                outputs = model(
                    input_ids=ids.to(self._device),
                    attention_mask=masks.to(self._device),
                    labels=labels.to(self._device),
                )
                loss = outputs.loss
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()

                loss_val = float(loss.item())
                if not (math.isnan(loss_val) or math.isinf(loss_val)):
                    epoch_loss += loss_val
                    batch_count += 1

                done_steps += 1
                pct = 20.0 + (done_steps / total_steps) * 68.0
                if progress_cb:
                    progress_cb(
                        pct,
                        2,
                        f"Epoch {epoch}/{num_epochs} · Step {batch_idx}/{batches_per_epoch} "
                        f"(train_loss={loss_val:.4f})",
                    )

            avg_train = round(epoch_loss / max(batch_count, 1), 6)
            avg_val = evaluate_lm_loss(
                model, val_examples, tokenizer.pad_token_id, self._device, batch_size=eff_batch
            )
            loss_history.append({
                "epoch": epoch,
                "train_loss": avg_train,
                "val_loss": avg_val,
            })
            logger.info(
                "Local fine-tune Epoch %d/%d — train_loss=%.6f, val_loss=%.6f",
                epoch,
                num_epochs,
                avg_train,
                avg_val,
            )

        duration = round(time.time() - start_time, 2)

        if progress_cb:
            progress_cb(92, 3, "Saving trained LoRA adapter checkpoint locally...")

        save_dir = s.finetuned_adapter_path
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(save_dir))
        tokenizer.save_pretrained(str(save_dir))

        results = {
            "model_name": s.model_name,
            "epochs": num_epochs,
            "batch_size": eff_batch,
            "learning_rate": lr,
            "lora_r": s.lora_r,
            "lora_alpha": s.lora_alpha,
            "loss_history": loss_history,
            "training_loss": loss_history[-1]["train_loss"],
            "validation_loss": loss_history[-1]["val_loss"],
            "duration_seconds": duration,
            "dataset_size": {
                "train": len(train_examples),
                "val": len(val_examples),
                "test": len(val_examples),
            },
            "device": self._device,
        }

        with open(save_dir / "training_results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        logger.info(
            "Local fine-tuning complete in %.2fs (train=%.4f, val=%.4f) → %s",
            duration,
            results["training_loss"],
            results["validation_loss"],
            save_dir,
        )
        return results
