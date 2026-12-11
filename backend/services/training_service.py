"""
Training service — routes fine-tuning through Local PyTorch Engine or Kaggle GPU.

Flow:
    - Local Machine: runs real PyTorch + PEFT LoRA fine-tuning asynchronously in
      a background worker thread, saving weights to ./models/checkpoints/finetuned
      and reloading ChatService's live adapter.
    - Kaggle GPU: uploads training data to HF Hub, pushes notebook to Kaggle,
      and downloads the trained adapter upon completion.
"""

import shutil
from typing import Optional

from backend.models.database import (
    clear_forgotten_records,
    clear_unlearning_logs,
    get_active_version,
    get_compute_target,
    get_training_records,
    save_model_version,
)
from backend.services.kaggle_service import clear_active_job, get_active_job, get_kaggle_service
from backend.services.local_job_manager import (
    clear_local_job,
    get_local_job_status,
    is_local_job_active,
    start_local_job,
    update_local_job,
)
from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


def _next_finetune_version(old_v: str) -> str:
    try:
        base_num = float(old_v.replace("v", "").split("-")[0])
        return f"v{round(base_num + 0.1, 1)}"
    except Exception:
        return "v1.1"


def _launch_local_training(
    records: list[dict],
    epochs: Optional[int],
    batch_size: Optional[int],
    learning_rate: Optional[float],
) -> dict:
    """Kick off real local PyTorch LoRA training in a background thread."""
    if is_local_job_active("finetune"):
        current = get_local_job_status("finetune")
        return {
            "job_type": "finetune",
            "kernel_slug": "local-cpu-engine",
            "status": current.get("status", "running"),
            "message": "A local fine-tuning job is already in progress.",
        }

    settings = get_settings()
    unlearned_path = settings.unlearned_adapter_path
    if unlearned_path.exists():
        try:
            shutil.rmtree(unlearned_path)
            logger.info("Purged stale unlearned adapter folder: %s", unlearned_path)
        except Exception as e:
            logger.warning("Failed to purge unlearned adapter folder: %s", e)

    clear_forgotten_records()
    clear_unlearning_logs()

    def _worker(cancel_event) -> dict:
        from backend.services.chat_service import get_chat_service
        from training.local_trainer import LocalLoRATrainer

        chat_svc = get_chat_service()
        chat_svc.release_models_for_training()

        def _progress(pct: float, stage_num: int, text: str) -> None:
            update_local_job(
                "finetune",
                progress_percent=pct,
                stage_num=stage_num,
                stage_text=text,
            )

        trainer = LocalLoRATrainer(settings=settings)
        results = trainer.train(
            records=records,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            progress_cb=_progress,
            cancel_event=cancel_event,
        )

        old_v = get_active_version()
        new_v = _next_finetune_version(old_v)
        save_model_version(
            version=new_v,
            checkpoint_path=str(settings.finetuned_adapter_path),
            description=(
                f"Local LoRA fine-tuning on {len(records)} memories "
                f"(train={results['training_loss']:.4f}, val={results['validation_loss']:.4f})"
            ),
            parent_version=old_v,
            training_loss=results["training_loss"],
            validation_loss=results["validation_loss"],
        )
        settings.active_model_version = new_v
        results["model_version"] = new_v

        update_local_job("finetune", progress_percent=96, stage_num=3, stage_text="Activating trained LoRA adapter in chat engine...")
        chat_svc.reload_adapter("finetuned")

        return {
            "results": results,
            "message": (
                f"Local LoRA fine-tuning completed in {results['duration_seconds']:.1f}s "
                f"(loss={results['training_loss']:.4f})."
            ),
        }

    return start_local_job(
        job_type="finetune",
        worker_fn=_worker,
        initial_stage=f"Starting real PyTorch LoRA fine-tuning on {len(records)} memories...",
        device_label="local-cpu-engine",
    )


class TrainingService:
    """Manages model training via Local PyTorch Engine or Kaggle remote GPU execution."""

    def __init__(self) -> None:
        self._kaggle = get_kaggle_service()

    async def start_training(
        self,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        learning_rate: Optional[float] = None,
    ) -> dict:
        """Start LoRA fine-tuning on Local Machine or Kaggle GPU."""
        target = get_compute_target()

        records = get_training_records()
        if not records:
            raise ValueError(
                "No training data available. Upload a CSV or load built-in data first."
            )

        if target == "local":
            clear_active_job("finetune")
            return _launch_local_training(records, epochs, batch_size, learning_rate)

        clear_local_job("finetune")

        existing = get_active_job("finetune")
        if existing and existing.get("status") in ("queued", "running"):
            return {
                "job_type": "finetune",
                "kernel_slug": existing["kernel_slug"],
                "status": existing["status"],
                "message": "A fine-tuning job is already running on Kaggle.",
            }

        clear_forgotten_records()
        clear_unlearning_logs()

        settings = get_settings()
        unlearned_path = settings.unlearned_adapter_path
        if unlearned_path.exists():
            try:
                shutil.rmtree(unlearned_path)
                logger.info("Purged stale unlearned adapter folder: %s", unlearned_path)
            except Exception as e:
                logger.warning("Failed to purge unlearned adapter folder: %s", e)

        try:
            from huggingface_hub import HfApi
            if settings.hf_username and settings.hf_unlearn_repo and settings.hf_token:
                hf_api = HfApi(token=settings.hf_token)
                repo_id = f"{settings.hf_username}/{settings.hf_unlearn_repo}"
                try:
                    hf_api.delete_repo(repo_id=repo_id, repo_type="model")
                    logger.info("Deleted stale unlearned adapter from HF Hub: %s", repo_id)
                except Exception:
                    pass
        except Exception as e:
            logger.warning("Failed to delete unlearned adapter from HF Hub: %s", e)

        try:
            logger.info("Uploading %d training records to HF Hub...", len(records))
            self._kaggle.upload_training_data_to_hf(records)

            if epochs:
                settings.training_epochs = epochs
            if batch_size:
                settings.training_batch_size = batch_size
            if learning_rate:
                settings.training_learning_rate = learning_rate

            logger.info("Pushing fine-tuning notebook to Kaggle...")
            job = self._kaggle.push_finetune_notebook()

            return {
                "job_type": job["job_type"],
                "kernel_slug": job["kernel_slug"],
                "status": job["status"],
                "message": "Fine-tuning notebook executing on Kaggle GPU.",
            }
        except Exception as kaggle_err:
            logger.error("Kaggle fine-tuning submission failed: %s", kaggle_err)
            raise RuntimeError(
                f"Kaggle fine-tuning failed: {kaggle_err}. "
                "Please verify Kaggle authentication/connectivity or switch Compute to Local Machine."
            ) from kaggle_err

    async def check_training_status(self) -> dict:
        """Check the status of the fine-tuning job."""
        if get_compute_target() == "local" or is_local_job_active("finetune"):
            return get_local_job_status("finetune")
        try:
            return self._kaggle.check_status("finetune")
        except Exception as exc:
            logger.warning("Kaggle training status check failed: %s", exc)
            return {
                "job_type": "finetune",
                "kernel_slug": "",
                "status": "error",
                "has_results": False,
                "progress_percent": 0,
                "message": f"Kaggle status check failed: {exc}",
            }
