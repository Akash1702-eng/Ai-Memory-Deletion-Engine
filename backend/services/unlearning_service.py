"""
Unlearning service — routes gradient ascent through Local PyTorch Engine or Kaggle GPU.

Flow:
    1. Match user's forget queries against training DB to build proper Q&A forget texts
    2. Local Machine: runs real PyTorch Gradient Ascent (-loss.backward()) balanced
       with retain descent regularization asynchronously in a background thread,
       computes real before/after losses & MIA, saves ./models/checkpoints/unlearned,
       and updates DB + ChatService adapter cleanly.
    3. Kaggle GPU: uploads forget/retain data to HF Hub, pushes unlearning notebook,
       and downloads unlearned adapter upon completion.
"""

from typing import Optional

from backend.models.database import (
    delete_training_records_by_ids,
    get_active_version,
    get_compute_target,
    get_training_records,
    mark_records_as_forgotten,
    save_model_version,
    save_unlearning_log,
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
from utils.helpers import normalize
from utils.logger import get_logger

logger = get_logger(__name__)

_unlearning_service_instance: Optional["UnlearningService"] = None


def get_unlearning_service() -> "UnlearningService":
    global _unlearning_service_instance
    if _unlearning_service_instance is None:
        _unlearning_service_instance = UnlearningService()
    return _unlearning_service_instance


def _launch_local_unlearning(
    forget_texts: list[str],
    enriched_forget: list[str],
    retain_texts: list[str],
    test_queries: list[str],
    matched_ids: list[int],
    effective_epochs: Optional[int],
    learning_rate: Optional[float],
) -> dict:
    """Kick off real local PyTorch Gradient Ascent unlearning in a background thread."""
    if is_local_job_active("unlearn"):
        current = get_local_job_status("unlearn")
        return {
            "job_type": "unlearn",
            "kernel_slug": "local-cpu-engine",
            "status": current.get("status", "running"),
            "message": "A local unlearning job is already in progress.",
        }

    settings = get_settings()

    def _worker(cancel_event) -> dict:
        from backend.services.chat_service import get_chat_service
        from unlearning.local_unlearner import LocalGradientAscentUnlearner

        chat_svc = get_chat_service()
        chat_svc.release_models_for_training()

        def _progress(pct: float, stage_num: int, text: str) -> None:
            update_local_job(
                "unlearn",
                progress_percent=pct,
                stage_num=stage_num,
                stage_text=text,
            )

        unlearner = LocalGradientAscentUnlearner(settings=settings)
        results = unlearner.unlearn(
            forget_texts=enriched_forget,
            retain_texts=retain_texts,
            test_queries=test_queries,
            epochs=effective_epochs,
            learning_rate=learning_rate,
            progress_cb=_progress,
            cancel_event=cancel_event,
        )

        # Persist DB & retrieval state only after Gradient Ascent succeeds cleanly
        if matched_ids:
            mark_records_as_forgotten(matched_ids, enriched_forget)
            delete_training_records_by_ids(matched_ids)
        try:
            from backend.services.document_retrieval_service import get_document_retrieval_service
            get_document_retrieval_service().invalidate_cache()
        except Exception:
            pass

        old_v = get_active_version()
        new_v = f"{old_v}-unlearned" if "-unlearned" not in old_v else old_v

        save_unlearning_log(
            category="selective_memory",
            num_samples=len(matched_ids) if matched_ids else len(forget_texts),
            version_before=old_v,
            version_after=new_v,
            loss_before=results["loss_before"],
            loss_after=results["loss_after"],
            epochs=results["epochs_run"],
            duration=results["duration_seconds"],
        )
        save_model_version(
            version=new_v,
            checkpoint_path=str(settings.unlearned_adapter_path),
            description=(
                f"Local Gradient Ascent unlearning of {len(matched_ids) or len(forget_texts)} record(s) "
                f"(loss {results['loss_before']:.4f} → {results['loss_after']:.4f})"
            ),
            parent_version=old_v,
            training_loss=results["loss_after"],
        )
        settings.active_model_version = new_v

        results["model_version_before"] = old_v
        results["model_version_after"] = new_v
        results["model_version"] = new_v

        update_local_job(
            "unlearn",
            progress_percent=96,
            stage_num=3,
            stage_text="Activating unlearned LoRA adapter in chat engine...",
        )
        chat_svc.reload_adapter("unlearned")

        return {
            "results": results,
            "message": (
                f"Local Gradient Ascent completed in {results['duration_seconds']:.1f}s "
                f"(loss {results['loss_before']:.4f} → {results['loss_after']:.4f})."
            ),
        }

    return start_local_job(
        job_type="unlearn",
        worker_fn=_worker,
        initial_stage=f"Starting real PyTorch Gradient Ascent on {len(enriched_forget)} targets...",
        device_label="local-cpu-engine",
    )


class UnlearningService:
    """Manages unlearning via Local PyTorch Engine or Kaggle remote GPU execution."""

    def __init__(self) -> None:
        self._kaggle = get_kaggle_service()

    def _enrich_forget_texts(
        self, raw_forget_texts: list[str]
    ) -> tuple[list[str], list[str], list[int]]:
        """
        Match user-provided forget queries against the training database.

        If a forget text looks like a question (no "Answer:" in it), search
        the DB for matching Q&A pairs and build proper forget texts with
        full Q&A content. Also auto-generates retain texts from non-matching records.
        """
        records = get_training_records()
        if not records:
            return raw_forget_texts, [], []

        matched_ids: list[int] = []
        enriched_forget: list[str] = []

        stop_words = {
            "what", "is", "my", "the", "a", "an", "do", "does", "are", "am",
            "i", "me", "you", "your", "tell", "about", "can", "could", "would",
            "please", "how", "when", "where", "which", "who", "whom", "whose",
            "that", "this", "it", "its", "in", "on", "at", "to", "for", "of",
            "with", "by", "from", "and", "or", "but", "not", "so", "if", "then",
        }

        for forget_input in raw_forget_texts:
            forget_lower = normalize(forget_input)

            if "answer:" in forget_lower and "question:" in forget_lower:
                enriched_forget.append(forget_input)
                # Still check if it matches a DB ID so records get removed cleanly
                q_part = normalize(
                    forget_input[
                        forget_input.lower().find("question:") + len("question:") :
                        forget_input.lower().find("answer:")
                    ]
                )
                for rec in records:
                    if normalize(rec["question"]) == q_part and rec["id"] not in matched_ids:
                        matched_ids.append(rec["id"])
                        break
                continue

            best_match = None
            best_score = 0
            forget_keywords = [
                w for w in forget_lower.split() if len(w) > 1 and w not in stop_words
            ]

            for rec in records:
                q_lower = normalize(rec["question"])
                a_lower = normalize(rec["answer"])
                rec_text = f"{q_lower} {a_lower}"

                score = sum(1 for kw in forget_keywords if kw in rec_text)
                if forget_lower in q_lower or q_lower in forget_lower:
                    score += 5

                if score > best_score:
                    best_score = score
                    best_match = rec

            if best_match and best_score >= 1:
                formatted = f"Question: {best_match['question']}\nAnswer: {best_match['answer']}"
                enriched_forget.append(formatted)
                if best_match["id"] not in matched_ids:
                    matched_ids.append(best_match["id"])
                logger.info(
                    "Matched forget input '%s' -> Record #%d: '%s' (score=%d)",
                    forget_input, best_match["id"], best_match["question"], best_score,
                )
            else:
                enriched_forget.append(forget_input)
                logger.info("No DB match for forget input '%s' — using raw text", forget_input)

        auto_retain = [
            f"Question: {rec['question']}\nAnswer: {rec['answer']}"
            for rec in records
            if rec["id"] not in matched_ids
        ]
        return enriched_forget, auto_retain, matched_ids

    async def start_unlearning(
        self,
        forget_texts: list[str],
        retain_texts: Optional[list[str]] = None,
        test_queries: Optional[list[str]] = None,
        num_epochs: Optional[int] = None,
        learning_rate: Optional[float] = None,
        epochs: Optional[int] = None,
        **kwargs,
    ) -> dict:
        """Start gradient ascent unlearning on Local Machine or Kaggle GPU."""
        if not forget_texts:
            raise ValueError("No forget texts provided.")

        target = get_compute_target()
        settings = get_settings()
        effective_epochs = epochs if epochs is not None else num_epochs
        if effective_epochs is not None:
            settings.unlearning_epochs = effective_epochs
        if learning_rate is not None:
            settings.unlearning_learning_rate = learning_rate

        enriched_forget, auto_retain, matched_ids = self._enrich_forget_texts(forget_texts)
        final_retain = retain_texts if retain_texts else auto_retain
        final_test_queries = test_queries if test_queries else forget_texts

        logger.info(
            "Preparing unlearning: %d forget, %d retain, %d test queries, %d matched IDs (target=%s)",
            len(enriched_forget), len(final_retain), len(final_test_queries), len(matched_ids), target,
        )

        if target == "local":
            clear_active_job("unlearn")
            return _launch_local_unlearning(
                forget_texts=forget_texts,
                enriched_forget=enriched_forget,
                retain_texts=final_retain,
                test_queries=final_test_queries,
                matched_ids=matched_ids,
                effective_epochs=effective_epochs,
                learning_rate=learning_rate,
            )

        clear_local_job("unlearn")

        existing = get_active_job("unlearn")
        if existing and existing.get("status") in ("queued", "running"):
            return {
                "job_type": "unlearn",
                "kernel_slug": existing["kernel_slug"],
                "status": existing["status"],
                "message": "An unlearning job is already running on Kaggle.",
            }

        try:
            self._kaggle.upload_forget_retain_to_hf(
                forget_texts=enriched_forget,
                retain_texts=final_retain,
                test_queries=final_test_queries,
            )

            logger.info("Pushing unlearning notebook to Kaggle...")
            job = self._kaggle.push_unlearning_notebook()

            if matched_ids:
                mark_records_as_forgotten(matched_ids, enriched_forget)

            return {
                "job_type": job["job_type"],
                "kernel_slug": job["kernel_slug"],
                "status": job["status"],
                "message": "Gradient Ascent unlearning executing on Kaggle GPU.",
            }
        except Exception as kaggle_err:
            logger.error("Kaggle unlearning submission failed: %s", kaggle_err)
            raise RuntimeError(
                f"Kaggle unlearning failed: {kaggle_err}. "
                "Please verify Kaggle authentication/connectivity or switch Compute to Local Machine."
            ) from kaggle_err

    async def check_unlearning_status(self) -> dict:
        """Check the status of the unlearning job."""
        if get_compute_target() == "local" or is_local_job_active("unlearn"):
            return get_local_job_status("unlearn")
        try:
            return self._kaggle.check_status("unlearn")
        except Exception as exc:
            logger.warning("Kaggle unlearning status check failed: %s", exc)
            return {
                "job_type": "unlearn",
                "kernel_slug": "",
                "status": "error",
                "has_results": False,
                "progress_percent": 0,
                "message": f"Kaggle status check failed: {exc}",
            }
