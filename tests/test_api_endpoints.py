import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest
from fastapi.testclient import TestClient
from backend.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model" in data
    assert "compute" in data


def test_compute_target_settings(client):
    # GET compute target
    res_get = client.get("/api/settings/compute_target")
    assert res_get.status_code == 200
    data = res_get.json()
    assert "compute_target" in data
    original_target = data["compute_target"]

    # POST switch to local
    res_post_local = client.post("/api/settings/compute_target", json={"target": "local"})
    assert res_post_local.status_code == 200
    assert res_post_local.json()["compute_target"] == "local"

    # POST switch to kaggle
    res_post_kaggle = client.post("/api/settings/compute_target", json={"target": "kaggle"})
    assert res_post_kaggle.status_code == 200
    assert res_post_kaggle.json()["compute_target"] == "kaggle"

    # Restore original
    client.post("/api/settings/compute_target", json={"target": original_target})


def test_memories_endpoint(client):
    response = client.get("/api/memories")
    assert response.status_code == 200
    data = response.json()
    assert "records" in data
    assert "categories" in data
    assert "total" in data
    assert isinstance(data["records"], list)
    assert isinstance(data["categories"], list)


def test_pdf_documents_endpoint(client):
    response = client.get("/api/pdf/documents")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)


def test_job_status_endpoints(client):
    # Training status check
    res_train = client.get("/api/train-model/status")
    assert res_train.status_code == 200

    # Unlearning status check
    res_unlearn = client.get("/api/run-unlearning/status")
    assert res_unlearn.status_code == 200


def test_chat_stop_endpoint(client):
    # Stop endpoint test
    res = client.post("/api/chat/stop")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert "stopped" in data["message"].lower() or "received" in data["message"].lower()


def test_chat_history_and_memory(client):
    from backend.models.database import delete_training_records_by_ids

    test_sid = "pytest-isolated-session"
    res_mem_before = client.get("/api/memories")
    existing_ids = {r["id"] for r in res_mem_before.json()["records"]}

    try:
        # Test GET chat history for isolated session
        res_history = client.get(f"/api/chat/history?session_id={test_sid}")
        assert res_history.status_code == 200
        assert "messages" in res_history.json()

        # Test Teaching & Learning via Chat endpoint
        teach_payload = {
            "message": "Remember that our project lead is Dr. Elena Vance",
            "model_type": "auto",
            "session_id": test_sid,
        }
        res_chat = client.post("/api/chat", json=teach_payload)
        assert res_chat.status_code == 200
        chat_data = res_chat.json()
        assert "Elena" in chat_data["answer"] or "Elena" in str(chat_data.get("status_note", ""))
        assert chat_data.get("memory_saved") is True
        assert chat_data.get("session_id") == test_sid

        # Verify fact is saved to memories endpoint
        res_mem = client.get("/api/memories")
        assert res_mem.status_code == 200
        records = res_mem.json()["records"]
        assert any("Elena" in r.get("answer", "") or "Elena" in r.get("question", "") for r in records)

        # Verify POST /api/chat/message and GET /api/chat/sessions
        res_msg = client.post(
            "/api/chat/message",
            json={"role": "assistant", "content": "Follow-up logged.", "session_id": test_sid},
        )
        assert res_msg.status_code == 200

        res_sessions = client.get("/api/chat/sessions")
        assert res_sessions.status_code == 200
        sessions = res_sessions.json()["sessions"]
        matching = [s for s in sessions if s["id"] == test_sid]
        assert len(matching) == 1
        assert matching[0]["message_count"] >= 2

        # Test DELETE individual chat session (without wiping default history)
        res_del = client.delete(f"/api/chat/sessions/{test_sid}")
        assert res_del.status_code == 200
        assert res_del.json()["status"] == "ok"

        res_sessions_after = client.get("/api/chat/sessions")
        assert all(s["id"] != test_sid for s in res_sessions_after.json()["sessions"])
    finally:
        # Clean up any test training record inserted during the test
        res_mem_after = client.get("/api/memories")
        if res_mem_after.status_code == 200:
            added_ids = [
                r["id"]
                for r in res_mem_after.json()["records"]
                if r["id"] not in existing_ids and "Elena" in (r.get("answer", "") + r.get("question", ""))
            ]
            if added_ids:
                delete_training_records_by_ids(added_ids)
        client.delete(f"/api/chat/sessions/{test_sid}")


def test_before_after_evaluation_forgotten_texts_case_insensitive(monkeypatch):
    import asyncio
    from unittest.mock import MagicMock
    from backend.services.evaluation_service import EvaluationService
    import backend.models.database as db
    import backend.services.evaluation_service as eval_mod

    monkeypatch.setattr(db, "get_training_records", lambda: [])
    monkeypatch.setattr(db, "get_forgotten_record_ids", lambda: [1])
    monkeypatch.setattr(
        db,
        "get_forgotten_texts",
        lambda: ["Question: What is my name?\nAnswer: My name is Akash."],
    )
    monkeypatch.setattr(db, "get_unlearning_logs", lambda limit=10: [])

    mock_chat = MagicMock()
    mock_chat.tokenizer = MagicMock()
    mock_chat.device = "cpu"
    mock_chat._find_relevant_memories.return_value = []
    mock_chat.get_model.return_value = MagicMock()
    mock_chat._is_finetuned_available.return_value = True

    captured_expected = []
    captured_calls = []

    class DummyVerifier:
        def __init__(self, model, tokenizer, device="cpu"):
            pass

        def verify(
            self,
            test_queries,
            expected_answers=None,
            label="current",
            context_per_query=None,
            is_unlearned=False,
        ):
            captured_expected.append(expected_answers)
            captured_calls.append({
                "label": label,
                "context_per_query": context_per_query,
                "is_unlearned": is_unlearned,
            })
            return [
                {
                    "query": q,
                    "generated_answer": (
                        "I enjoy working on a wide range of project types including web development."
                        if label == "unlearned"
                        else "My name is Akash."
                    ),
                    "loss": 3.5 if label == "unlearned" else 0.05,
                    "perplexity": 33.1 if label == "unlearned" else 1.05,
                    "avg_confidence": 0.08 if label == "unlearned" else 0.99,
                    "label": label,
                }
                for q in test_queries
            ]

        compare_before_after = staticmethod(eval_mod.ForgettingVerifier.compare_before_after)

    class DummyMIA:
        def __init__(self, model, tokenizer, device="cpu"):
            pass

        def run_attack(self, members, non_members):
            return {"accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1": 0.5}

    monkeypatch.setattr(eval_mod, "ForgettingVerifier", DummyVerifier)
    monkeypatch.setattr(eval_mod, "MembershipInferenceAttack", DummyMIA)

    svc = EvaluationService(chat_service=mock_chat)
    res = asyncio.run(svc.run_before_after_evaluation(["What is my name?"]))

    assert captured_expected[0] == ["My name is Akash."]
    assert captured_calls[0]["label"] == "finetuned"
    assert captured_calls[0]["is_unlearned"] is False
    assert "My name is Akash." in captured_calls[0]["context_per_query"][0][0]
    assert captured_calls[1]["label"] == "unlearned"
    assert captured_calls[1]["is_unlearned"] is True
    assert captured_calls[1]["context_per_query"] == [[]]
    assert res["has_unlearning"] is True
    assert res["summary"]["queries_forgotten"] == 1
    assert res["comparisons"][0]["finetuned"]["answer"] == "My name is Akash."
    assert res["comparisons"][0]["unlearned"]["answer"] == "I don't have that information."
    assert res["comparisons"][0]["layer_audit"]["finetuned_weights"]["status"] == "REPLACED"
    assert "superseded by Unlearned LoRA" in res["comparisons"][0]["layer_audit"]["finetuned_weights"]["detail"]
    assert res["comparisons"][0]["layer_audit"]["unlearned_weights"]["status"] == "UNLEARNED"


def test_build_chat_prompt_unlearned_policy():
    from utils.helpers import build_chat_prompt

    prompt_normal = build_chat_prompt("What type of projects do I like?", [], is_unlearned=False)
    prompt_unlearned = build_chat_prompt("What type of projects do I like?", [], is_unlearned=True)
    prompt_with_mem = build_chat_prompt(
        "What type of projects do I like?",
        ["Q: What type of projects do I like? -> A: I like AI and machine learning projects."],
        is_unlearned=True,
    )

    assert "MEMORY UNLEARNING POLICY" not in prompt_normal
    assert "MEMORY UNLEARNING POLICY" in prompt_unlearned
    assert "I don't have that information." in prompt_unlearned
    assert "MEMORY UNLEARNING POLICY" not in prompt_with_mem


def test_local_job_manager_lifecycle():
    import time
    from backend.services.local_job_manager import (
        LocalJobCancelledError,
        cancel_local_job,
        clear_local_job,
        get_local_job_status,
        start_local_job,
        update_local_job,
    )

    jtype = "pytest-local-job"
    clear_local_job(jtype)
    try:
        def _ok_worker(cancel_ev):
            update_local_job(jtype, progress_percent=50, stage_num=2, stage_text="Step 1/1")
            return {"results": {"training_loss": 0.25}, "message": "Done."}

        start = start_local_job(jtype, _ok_worker, initial_stage="Init")
        assert start["status"] == "running"

        deadline = time.time() + 5
        while time.time() < deadline:
            st = get_local_job_status(jtype)
            if st["status"] == "complete":
                break
            time.sleep(0.05)

        st = get_local_job_status(jtype)
        assert st["status"] == "complete"
        assert st["has_results"] is True
        assert st["results"]["training_loss"] == 0.25

        def _cancel_worker(cancel_ev):
            for _ in range(40):
                if cancel_ev.is_set():
                    raise LocalJobCancelledError("Cancelled.")
                time.sleep(0.05)
            return {"results": {}, "message": "Finished."}

        start_local_job(jtype, _cancel_worker, initial_stage="Running")
        cancel_res = cancel_local_job(jtype)
        assert cancel_res["was_running"] is True
        st2 = get_local_job_status(jtype)
        assert st2["status"] == "cancelled"
    finally:
        clear_local_job(jtype)


def test_local_trainer_and_unlearner_real_pytorch(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import torch
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    from config.settings import get_settings
    from training.local_common import parse_qa_text
    import training.local_trainer as trainer_mod
    import unlearning.local_unlearner as unlearn_mod

    q, a = parse_qa_text("Question: Who is the team lead?\nAnswer: Sarah Jenkins.")
    assert q == "Who is the team lead?" and a == "Sarah Jenkins."

    s = get_settings()
    # Load cached Qwen2 tokenizer if available; otherwise tiny synthetic word tokenizer
    try:
        tok = AutoTokenizer.from_pretrained(
            s.model_name, cache_dir=s.model_cache_dir, local_files_only=True, trust_remote_code=True
        )
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        vocab_size = len(tok)
    except Exception:
        class _MiniTok:
            pad_token_id = 0
            eos_token_id = 1
            pad_token = "<pad>"
            eos_token = "<eos>"

            def encode(self, text, truncation=True, max_length=64, add_special_tokens=False):
                ids = [max(2, (abs(hash(w)) % 90) + 2) for w in text.split()[:max_length]]
                return ids or [2, 3]

            def __call__(self, text, return_tensors=None, truncation=True, max_length=64, padding=False):
                ids = self.encode(text, max_length=max_length)
                t = torch.tensor([ids], dtype=torch.long)
                return {"input_ids": t, "attention_mask": torch.ones_like(t)}

            def save_pretrained(self, d):
                pass

        tok = _MiniTok()
        vocab_size = 128

    tiny_cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )

    def _tiny_loader(*args, **kwargs):
        return Qwen2ForCausalLM(tiny_cfg), tok

    monkeypatch.setattr(trainer_mod, "load_base_model_and_tokenizer", _tiny_loader)
    monkeypatch.setattr(unlearn_mod, "load_base_model_and_tokenizer", _tiny_loader)

    ft_dir = tmp_path / "finetuned"
    ul_dir = tmp_path / "unlearned"
    fake_settings = SimpleNamespace(
        model_name="tiny-qwen2-test",
        model_cache_dir=str(tmp_path),
        hf_token="",
        training_epochs=2,
        training_batch_size=2,
        training_learning_rate=5e-3,
        training_max_seq_length=96,
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        lora_target_modules=["q_proj", "v_proj"],
        finetuned_adapter_path=ft_dir,
        unlearned_adapter_path=ul_dir,
        unlearning_epochs=3,
        unlearning_learning_rate=5e-3,
    )

    records = [
        {"question": "What is my name?", "answer": "My name is Akash."},
        {"question": "Where do I live?", "answer": "I live in Pune."},
    ]
    trainer = trainer_mod.LocalLoRATrainer(settings=fake_settings)
    tr_res = trainer.train(records, epochs=2, batch_size=2)
    assert len(tr_res["loss_history"]) == 2
    assert (ft_dir / "adapter_config.json").exists()
    assert (ft_dir / "adapter_model.safetensors").exists()

    unlearner = unlearn_mod.LocalGradientAscentUnlearner(settings=fake_settings)
    ul_res = unlearner.unlearn(
        forget_texts=["Question: What is my name?\nAnswer: My name is Akash."],
        retain_texts=["Question: Where do I live?\nAnswer: I live in Pune."],
        epochs=3,
    )
    assert len(ul_res["loss_curve"]) == 3
    assert ul_res["loss_after"] >= ul_res["loss_before"]
    assert (ul_dir / "adapter_config.json").exists()
    assert (ul_dir / "adapter_model.safetensors").exists()


def test_kaggle_mode_never_silently_falls_back_to_local(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    import pytest
    import backend.services.training_service as tr_mod
    import backend.services.unlearning_service as ul_mod

    isolated_settings = SimpleNamespace(
        unlearned_adapter_path=tmp_path / "unlearned",
        hf_username="",
        hf_unlearn_repo="",
        hf_token="",
        training_epochs=3,
        training_batch_size=4,
        training_learning_rate=2e-4,
    )
    monkeypatch.setattr(tr_mod, "get_settings", lambda: isolated_settings)
    monkeypatch.setattr(tr_mod, "get_compute_target", lambda: "kaggle")
    monkeypatch.setattr(tr_mod, "get_active_job", lambda j: None)
    monkeypatch.setattr(tr_mod, "get_training_records", lambda: [{"id": 1, "question": "Q?", "answer": "A."}])
    monkeypatch.setattr(tr_mod, "clear_forgotten_records", lambda: None)
    monkeypatch.setattr(tr_mod, "clear_unlearning_logs", lambda: None)
    monkeypatch.setattr(tr_mod, "clear_local_job", lambda j: None)
    local_tr_called = []
    monkeypatch.setattr(tr_mod, "_launch_local_training", lambda *a, **k: local_tr_called.append(True))

    mock_kaggle = MagicMock()
    mock_kaggle.upload_training_data_to_hf.return_value = "repo/data"
    mock_kaggle.push_finetune_notebook.side_effect = ValueError("Kaggle API authentication failed: 401")
    monkeypatch.setattr(tr_mod, "get_kaggle_service", lambda: mock_kaggle)

    tr_svc = tr_mod.TrainingService()
    with pytest.raises(RuntimeError, match="Kaggle fine-tuning failed"):
        asyncio.run(tr_svc.start_training(epochs=1, batch_size=2))
    assert not local_tr_called

    monkeypatch.setattr(ul_mod, "get_compute_target", lambda: "kaggle")
    monkeypatch.setattr(ul_mod, "get_active_job", lambda j: None)
    monkeypatch.setattr(ul_mod, "get_training_records", lambda: [{"id": 1, "question": "Q?", "answer": "A."}])
    monkeypatch.setattr(ul_mod, "mark_records_as_forgotten", lambda *a, **k: None)
    monkeypatch.setattr(ul_mod, "clear_local_job", lambda j: None)
    local_ul_called = []
    monkeypatch.setattr(ul_mod, "_launch_local_unlearning", lambda *a, **k: local_ul_called.append(True))

    mock_kaggle_ul = MagicMock()
    mock_kaggle_ul.upload_forget_retain_to_hf.return_value = "repo/data"
    mock_kaggle_ul.push_unlearning_notebook.side_effect = ValueError("Kaggle API authentication failed: 401")
    monkeypatch.setattr(ul_mod, "get_kaggle_service", lambda: mock_kaggle_ul)

    ul_svc = ul_mod.UnlearningService()
    with pytest.raises(RuntimeError, match="Kaggle unlearning failed"):
        asyncio.run(ul_svc.start_unlearning(forget_texts=["Question: Q?\nAnswer: A."]))
    assert not local_ul_called


def test_kaggle_mode_status_ignores_stale_local_job(monkeypatch):
    import asyncio
    from unittest.mock import MagicMock
    import backend.services.training_service as tr_mod
    import backend.services.unlearning_service as ul_mod

    monkeypatch.setattr(tr_mod, "get_compute_target", lambda: "kaggle")
    monkeypatch.setattr(tr_mod, "is_local_job_active", lambda j: False)
    monkeypatch.setattr(
        tr_mod,
        "get_local_job_status",
        lambda j: {"job_type": j, "kernel_slug": "local-cpu-engine", "status": "complete"},
    )
    mock_kaggle = MagicMock()
    mock_kaggle.check_status.side_effect = RuntimeError("Kaggle check unreachable")
    monkeypatch.setattr(tr_mod, "get_kaggle_service", lambda: mock_kaggle)

    tr_status = asyncio.run(tr_mod.TrainingService().check_training_status())
    assert tr_status["kernel_slug"] != "local-cpu-engine"
    assert tr_status["status"] == "error"

    monkeypatch.setattr(ul_mod, "get_compute_target", lambda: "kaggle")
    monkeypatch.setattr(ul_mod, "is_local_job_active", lambda j: False)
    monkeypatch.setattr(
        ul_mod,
        "get_local_job_status",
        lambda j: {"job_type": j, "kernel_slug": "local-cpu-engine", "status": "complete"},
    )
    monkeypatch.setattr(ul_mod, "get_kaggle_service", lambda: mock_kaggle)

    ul_status = asyncio.run(ul_mod.UnlearningService().check_unlearning_status())
    assert ul_status["kernel_slug"] != "local-cpu-engine"
    assert ul_status["status"] == "error"


def test_kaggle_push_retries_with_refresh_on_401(monkeypatch):
    from unittest.mock import MagicMock
    import backend.services.kaggle_service as ks_mod

    ks_mod.clear_active_job("finetune")
    svc = ks_mod.KaggleService()
    api_calls = []

    def fake_get_api(force_refresh=False):
        api_calls.append(force_refresh)
        m = MagicMock()
        m.config_values = {"username": "akashkhurd"}
        return m

    attempts = []

    def fake_push(api, notebook, slug, title):
        attempts.append(len(attempts) + 1)
        if len(attempts) == 1:
            raise RuntimeError("401 Client Error: Unauthorized")

    monkeypatch.setattr(svc, "_get_api", fake_get_api)
    monkeypatch.setattr(svc, "_push_notebook", fake_push)
    monkeypatch.setattr(svc, "_generate_finetune_notebook", lambda: {"cells": []})

    try:
        job = svc.push_finetune_notebook()
        assert job["kernel_slug"] == "akashkhurd/memory-engine-finetune"
        assert job["status"] == "queued"
        assert api_calls == [False, True]
        assert attempts == [1, 2]
    finally:
        ks_mod.clear_active_job("finetune")


def test_pdf_qa_extraction_universal_and_clean():
    from backend.services.pdf_upload_service import PDFUploadService

    svc = PDFUploadService()

    # 1. Acceptance email PDF with headers, links, email digits, and itemized conditions
    email_pdf_text = """AKASH KHURD <akash.1252030027@vit.edu>
PAUL 2026 - Notification of Acceptance
1 message
Microsoft CMT <noreply@msr-cmt.org> Sat, Oct 24, 2026 at 9:28 AM
Reply-T o: Paul Conf <paul.2026@poornima.edu.in>
To: Akash Santosh Khurd <akash.1252030027@vit.edu>
Dear Akash Santosh Khurd,
Congratulations!!
Your article: PID 612 - CreditAI: An Explainable Machine Learning Framework has been "Accepted" for the 9th International Conference on Pattern Analysis, Understanding and Learning.
The acceptance of your paper is subject to other terms and conditions listed below:
(1) The article should be revised according to the reviewers' recommendations.
(2) The article should contain less than 10% plagiarism (Turnitin), excluding references. AI should be 0%.
(3) Maximum paper length of the manuscript should not exceed 15 pages including references.
(4) Follow CCIS, Springer Nature (
http://www.springer.com/gp/computer-science/lncs ).
After revision, submit the following documents through the Microsoft CMT portal:
(1) Camera Ready Copy (.DOC or .DOCX) file.
(2) Copyright form and registration fee payment proof.
"""
    norm1 = svc._normalize_document_text(email_pdf_text)
    an1 = svc._perform_deep_analysis(norm1, 2, "PAUL_2026_Notification.pdf", {})
    assert not any(e["type"] == "phone" for e in an1["sensitive_entities"])
    qas1 = svc._text_to_qa_pairs(norm1, source_file="PAUL_2026_Notification.pdf", entities=an1["sensitive_entities"], summary=an1["summary"])
    qs1_lower = [q["question"].lower() for q in qas1]
    assert not any("what is the to" in q or "what is the reply" in q or "what is the your " in q or "( http" in q for q in qs1_lower)
    assert any("recipient" in q for q in qs1_lower)
    assert any("acceptance" in q or "approval" in q for q in qs1_lower)
    assert any("plagiarism" in q for q in qs1_lower)
    assert any("submitted" in q for q in qs1_lower)

    # 2. Cover letter PDF
    cover_text = """Akash Santosh Khurd
To: Human Resources - 4th Year PhD Program in Computer Science at IIT Kanpur
Subject: Research Internship Application in Machine Unlearning

My application proposes a gradient ascent unlearning pipeline for large language models.
Deadline: January 15, 2027.
"""
    norm2 = svc._normalize_document_text(cover_text)
    an2 = svc._perform_deep_analysis(norm2, 1, "Cover_Letter.pdf", {})
    qas2 = svc._text_to_qa_pairs(norm2, source_file="Cover_Letter.pdf", entities=an2["sensitive_entities"], summary=an2["summary"])
    qs2_lower = [q["question"].lower() for q in qas2]
    assert not any(q.endswith("to?") for q in qs2_lower)
    assert any("recipient" in q for q in qs2_lower)
    assert any("subject" in q for q in qs2_lower)
    assert any("deadline" in q for q in qs2_lower)

    # 3. Research paper PDF (both approach and experimental findings preserved separately)
    paper_text = """# CreditAI: Multi-Agent Credit Risk Assessment
## Abstract
CreditAI proposes an explainable stacked ensemble combining XGBoost and LightGBM.
Experimental results demonstrate that CreditAI achieves 94.2% AUC across benchmark datasets.
## Deployment Notes
Deployment notes:
1. Encrypt sensitive PII features at rest.
2. Inference latency shall not exceed 250ms per request.
"""
    norm3 = svc._normalize_document_text(paper_text)
    an3 = svc._perform_deep_analysis(norm3, 4, "CreditAI_Paper.pdf", {})
    qas3 = svc._text_to_qa_pairs(norm3, source_file="CreditAI_Paper.pdf", entities=an3["sensitive_entities"], summary=an3["summary"])
    qs3_lower = [q["question"].lower() for q in qas3]
    assert any("approach" in q or "method" in q for q in qs3_lower)
    assert any("experimental results" in q or "findings" in q for q in qs3_lower)
    assert any("deployment notes" in q for q in qs3_lower)

    # 4. Invoice PDF
    invoice_text = """Invoice Number: INV-2026-8841
Client Name: Acme Analytics Pvt Ltd
Total Amount: $1,850
Payment Terms: Net 30 days from invoice issue date.
"""
    norm4 = svc._normalize_document_text(invoice_text)
    an4 = svc._perform_deep_analysis(norm4, 1, "Invoice_8841.pdf", {})
    qas4 = svc._text_to_qa_pairs(norm4, source_file="Invoice_8841.pdf", entities=an4["sensitive_entities"], summary=an4["summary"])
    qs4_lower = [q["question"].lower() for q in qas4]
    assert any("invoice number" in q for q in qs4_lower)
    assert any("total amount" in q for q in qs4_lower)


def test_pdf_entity_list_answer_grounded_and_respects_unlearning(monkeypatch):
    from backend.services.chat_service import ChatService
    from utils.helpers import build_chat_prompt
    import backend.models.database as db

    prompt_grounded = build_chat_prompt(
        "list of emails from pdf",
        document_context="Microsoft CMT <noreply@msr-cmt.org>",
    )
    assert "STRICT GROUNDING" in prompt_grounded

    svc = ChatService()
    sample_doc = {
        "id": "doc-test-emails",
        "filename": "PAUL_2026.pdf",
        "raw_text": (
            "From: Microsoft CMT <noreply@msr-cmt.org>\n"
            "Reply-To: Paul Conf <paul.2026@poornima.edu.in>\n"
            "To: Akash <akash.1252030027@vit.edu>\n"
            "Chair: Debasmita <debasmita.ghosh@poornima.edu>\n"
        ),
        "metadata": {"sensitive_entities": []},
    }
    monkeypatch.setattr(db, "get_pdf_documents", lambda: [sample_doc])
    monkeypatch.setattr(db, "get_pdf_document_by_id", lambda did: sample_doc)
    monkeypatch.setattr(db, "get_forgotten_texts", lambda: [])

    ans = svc._find_document_entity_answer("list of emails from pdf")
    assert ans is not None
    assert "paul.2026@poornima.edu.in" in ans
    assert "akash.1252030027@vit.edu" in ans
    assert "debasmita.ghosh@poornima.edu" in ans
    assert "login.microsoftonline.com" not in ans

    monkeypatch.setattr(db, "get_forgotten_texts", lambda: ["Question: What is the email?\nAnswer: akash.1252030027@vit.edu"])
    ans_filtered = svc._find_document_entity_answer("list of emails from pdf")
    assert ans_filtered is not None
    assert "akash.1252030027@vit.edu" not in ans_filtered
    assert "paul.2026@poornima.edu.in" in ans_filtered


def test_delete_single_chat_message_and_memory_record(client):
    from backend.models.database import delete_training_records_by_ids

    sid = "pytest-clear-qa-session"
    res_mem_before = client.get("/api/memories")
    existing_ids = {r["id"] for r in res_mem_before.json()["records"]}

    try:
        r_teach = client.post(
            "/api/chat",
            json={
                "message": "Remember that my test project code is Orion-99",
                "model_type": "auto",
                "session_id": sid,
            },
        )
        assert r_teach.status_code == 200
        d_teach = r_teach.json()
        assert d_teach.get("user_message_id") is not None
        assert d_teach.get("assistant_message_id") is not None

        # Delete just the assistant reply via single-message DELETE endpoint
        r_del_msg = client.delete(f"/api/chat/message/{d_teach['assistant_message_id']}")
        assert r_del_msg.status_code == 200
        assert r_del_msg.json()["deleted"] is True

        r_hist = client.get(f"/api/chat/history?session_id={sid}")
        assert r_hist.status_code == 200
        msg_ids = [m["id"] for m in r_hist.json()["messages"]]
        assert d_teach["user_message_id"] in msg_ids
        assert d_teach["assistant_message_id"] not in msg_ids

        # Delete the single memory record via DELETE /api/memories/{id}
        mems_now = client.get("/api/memories").json()["records"]
        new_recs = [r for r in mems_now if r["id"] not in existing_ids and "Orion-99" in r.get("answer", "")]
        assert len(new_recs) >= 1
        rec_id = new_recs[0]["id"]

        r_del_mem = client.delete(f"/api/memories/{rec_id}")
        assert r_del_mem.status_code == 200
        assert r_del_mem.json()["status"] == "ok"
        assert client.delete(f"/api/memories/{rec_id}").status_code == 404
    finally:
        res_mem_after = client.get("/api/memories")
        if res_mem_after.status_code == 200:
            leftover = [
                r["id"]
                for r in res_mem_after.json()["records"]
                if r["id"] not in existing_ids and "Orion-99" in (r.get("answer", "") + r.get("question", ""))
            ]
            if leftover:
                delete_training_records_by_ids(leftover)
        client.delete(f"/api/chat/sessions/{sid}")


def test_unlearned_pdf_blocked_from_retrieval_and_chat_answers(monkeypatch):
    import backend.models.database as db
    from backend.services.chat_service import ChatService
    from backend.services.document_retrieval_service import get_document_retrieval_service

    paul_doc = {
        "id": "doc-paul-unlearned",
        "filename": "PAUL 2026 - Notification of Acceptance.pdf",
        "page_count": 2,
        "total_records": 3,
        "record_ids": [425, 426, 429],
        "summary": "Acceptance notification for PID 612 CreditAI at PAUL 2026.",
        "raw_text": (
            "Your article: PID 612 - CreditAI has been accepted at "
            "9th International Conference on Pattern Analysis, Understanding and Learning.\n"
            "Plagiarism similarity index must be below 15%.\n"
            "Contact: paul.2026@poornima.edu.in | Dear Akash"
        ),
        "metadata": {
            "domain": "academic",
            "categories": ["acceptance"],
            "pages": [
                {
                    "page_number": 1,
                    "text": (
                        "Your article: PID 612 - CreditAI has been accepted at "
                        "9th International Conference on Pattern Analysis, Understanding and Learning.\n"
                        "Plagiarism similarity index must be below 15%.\n"
                        "Contact: paul.2026@poornima.edu.in | Dear Akash"
                    ),
                }
            ],
        },
    }
    f_texts = [
        (
            "Question: What acceptance decision is stated in PAUL 2026?\n"
            "Answer: Your article: PID 612 - CreditAI: An Explainable Machine Learning "
            "Framework for Alternative Credit Risk Assessment has been accepted at "
            "9th International Conference on Pattern Analysis, Understanding and Learning."
        ),
        (
            "Question: What is the plagiarism rule?\n"
            "Answer: Plagiarism similarity index must be below 15%."
        ),
        (
            "Question: Who is the author contact?\n"
            "Answer: Dear Akash, contact paul.2026@poornima.edu.in"
        ),
    ]

    monkeypatch.setattr(db, "get_pdf_documents", lambda: [paul_doc])
    monkeypatch.setattr(db, "get_pdf_document_by_id", lambda did: paul_doc if did == paul_doc["id"] else None)
    monkeypatch.setattr(db, "get_training_records", lambda: [])
    monkeypatch.setattr(db, "get_forgotten_record_ids", lambda: {425, 426, 429})
    monkeypatch.setattr(db, "get_forgotten_texts", lambda: f_texts)

    retrieval = get_document_retrieval_service()
    retrieval.invalidate_cache()
    try:
        assert db.get_active_pdf_documents() == []
        assert len(db.get_forgotten_pdf_documents()) == 1
        # Evaluation audit access remains intact
        assert len(db.get_pdf_documents()) == 1

        # Forgotten PDF must not leak into retrieval or summary prompt context
        assert retrieval.retrieve_relevant_context("what is conference name?") == (None, None)
        assert retrieval.build_document_summary_prompt_context() == ("", {})

        svc = ChatService()
        monkeypatch.setattr(svc, "_resolve_model_type", lambda mt: "unlearned")

        assert svc.generate("what is conference name?", "auto") == "I don't have that information."
        assert svc.generate("what is plagiarism limit?", "auto") == "I don't have that information."
        assert svc.generate("summarize the pdf", "auto") == "I don't have that information."
        assert svc.generate("list of emails from pdf", "auto") == "I don't have that information."
        assert svc.generate("what is CreditAI?", "auto") == "I don't have that information."
        assert svc.generate("who is Akash?", "auto") == "I don't have that information."

        # Unrelated general knowledge must not falsely trigger forgotten matching
        assert svc._matches_forgotten_data("What is the capital of Australia?") is False
        assert svc._matches_forgotten_data("What is machine learning?") is False
    finally:
        retrieval.invalidate_cache()


def test_partial_pdf_unlearning_keeps_active_chunks_and_redacts_forgotten(monkeypatch):
    import backend.models.database as db
    from backend.services.chat_service import ChatService
    from backend.services.document_retrieval_service import get_document_retrieval_service

    handbook_doc = {
        "id": "doc-handbook-partial",
        "filename": "company_handbook.pdf",
        "page_count": 1,
        "total_records": 2,
        "record_ids": [101, 102],
        "summary": (
            "Office working hours are 9 AM to 6 PM.\n"
            "The CEO personal bonus is Rs 950000 for 2026."
        ),
        "raw_text": (
            "Office working hours are 9 AM to 6 PM.\n"
            "The CEO personal bonus is Rs 950000 for 2026."
        ),
        "metadata": {
            "domain": "policy",
            "categories": ["policy"],
            "pages": [
                {
                    "page_number": 1,
                    "text": (
                        "Office working hours are 9 AM to 6 PM.\n"
                        "The CEO personal bonus is Rs 950000 for 2026."
                    ),
                }
            ],
        },
    }
    active_recs = [
        {
            "id": 102,
            "question": "What are office working hours?",
            "answer": "Office working hours are 9 AM to 6 PM.",
            "category": "document_data",
        }
    ]
    forgotten_texts = [
        "Question: What is the CEO personal bonus?\nAnswer: The CEO personal bonus is Rs 950000 for 2026."
    ]

    monkeypatch.setattr(db, "get_pdf_documents", lambda: [handbook_doc])
    monkeypatch.setattr(db, "get_pdf_document_by_id", lambda did: handbook_doc if did == handbook_doc["id"] else None)
    monkeypatch.setattr(db, "get_training_records", lambda: active_recs)
    monkeypatch.setattr(db, "get_forgotten_record_ids", lambda: {101})
    monkeypatch.setattr(db, "get_forgotten_texts", lambda: forgotten_texts)

    retrieval = get_document_retrieval_service()
    retrieval.invalidate_cache()
    try:
        assert len(db.get_active_pdf_documents()) == 1
        assert db.get_forgotten_pdf_documents() == []

        ctx, top_doc = retrieval.retrieve_relevant_context("What are office working hours?")
        assert ctx is not None
        assert top_doc is not None and top_doc["id"] == "doc-handbook-partial"
        assert "9 AM to 6 PM" in ctx
        assert "950000" not in ctx

        svc = ChatService()
        monkeypatch.setattr(svc, "_resolve_model_type", lambda mt: "unlearned")

        assert svc.generate("What is the CEO personal bonus?", "auto") == "I don't have that information."
        ans_hours = svc.generate("What are office working hours?", "auto")
        assert "9 AM to 6 PM" in ans_hours
    finally:
        retrieval.invalidate_cache()


def test_verifier_preserves_long_prompts_without_nan_fallback():
    import types
    import torch
    from transformers import AutoTokenizer
    from unlearning.verification import ForgettingVerifier
    from config.settings import get_settings

    settings = get_settings()
    tok = AutoTokenizer.from_pretrained(settings.model_name, cache_dir=settings.model_cache_dir)

    class _DummyModel:
        def eval(self):
            return self

        def __call__(self, input_ids, attention_mask=None, labels=None):
            batch, seq_len = input_ids.shape
            vocab = max(len(tok), int(input_ids.max().item()) + 10)
            logits = torch.zeros((batch, seq_len, vocab), dtype=torch.float32)
            # Assign non-zero probability mass to target tokens
            for pos in range(max(0, seq_len - 1)):
                next_tok = int(input_ids[0, pos + 1].item())
                logits[0, pos, next_tok] = 15.0
            # Verify target_labels actually has unmasked answer tokens (not all -100)
            assert labels is not None
            assert int((labels != -100).sum().item()) > 5
            loss = torch.tensor(0.0875)
            return types.SimpleNamespace(loss=loss, logits=logits)

        def generate(self, **kwargs):
            in_ids = kwargs["input_ids"]
            assert in_ids.shape[1] > 256  # Long prompt was NOT truncated at 256!
            assert kwargs.get("repetition_penalty") <= 1.1
            suffix = tok.encode("Revised manuscript with <10% Turnitin similarity.", add_special_tokens=False)
            return torch.cat([in_ids, torch.tensor([suffix], dtype=torch.long)], dim=1)

    long_mem = [
        "[document_section] Q: What terms, conditions, or requirements are listed? -> A: "
        + " ".join(["Authors must submit camera ready copy with under 10% plagiarism."] * 22)
    ]
    verifier = ForgettingVerifier(model=_DummyModel(), tokenizer=tok, device="cpu")
    res = verifier.verify(
        ["What terms, conditions, or requirements are listed?"],
        expected_answers=["Authors must submit camera ready copy with under 10% plagiarism."],
        label="finetuned",
        context_per_query=[long_mem],
    )
    assert len(res) == 1
    assert res[0]["loss"] == 0.0875
    assert res[0]["avg_confidence"] > 0.7
    assert "Turnitin" in res[0]["generated_answer"]


@pytest.mark.asyncio
async def test_email_service_dual_stack_first_and_nonblocking_timeout(monkeypatch):
    import time
    import smtplib
    from email.mime.multipart import MIMEMultipart
    import backend.services.email_service as email_svc

    calls = []

    class _RecordingSMTP:
        def __init__(self, host, port, timeout=None, context=None):
            calls.append((type(self).__name__, port, timeout))

        def ehlo(self):
            pass

        def starttls(self, context=None):
            pass

        def login(self, user, pw):
            pass

        def send_message(self, msg, from_addr=None, to_addrs=None):
            pass

        def quit(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(smtplib, "SMTP_SSL", _RecordingSMTP)
    monkeypatch.setattr(smtplib, "SMTP", _RecordingSMTP)

    msg = MIMEMultipart()
    email_svc._send_via_smtp(
        msg=msg,
        from_email="a@example.com",
        to_email="b@example.com",
        smtp_server="smtp.gmail.com",
        smtp_port=587,
        smtp_user="u",
        smtp_pass="p",
        timeout=12,
    )
    assert calls[0][0] == "_RecordingSMTP"  # Dual-stack standard socket tried FIRST
    assert calls[0][1] == 465
    assert calls[0][2] == 12

    # Verify non-blocking wrapper returns promptly when SMTP stalls
    import threading
    release_evt = threading.Event()

    def _slow_send(to_email, eval_data):
        release_evt.wait(timeout=2.0)
        return True

    monkeypatch.setattr(email_svc, "send_evaluation_report_email", _slow_send)
    t0 = time.monotonic()
    sent = await email_svc.send_evaluation_report_email_async(
        "user@example.com", {}, max_wait_seconds=0.05
    )
    elapsed = time.monotonic() - t0
    release_evt.set()
    assert sent is False
    assert elapsed < 0.35


@pytest.mark.asyncio
async def test_before_after_evaluation_no_forgotten_skips_warning(monkeypatch):
    import backend.models.database as db
    from backend.services.evaluation_service import EvaluationService
    import unlearning.verification as ver_mod
    import evaluation.membership_inference as mia_mod

    monkeypatch.setattr(db, "get_forgotten_record_ids", lambda: set())
    monkeypatch.setattr(db, "get_forgotten_texts", lambda: [])
    monkeypatch.setattr(db, "get_unlearning_logs", lambda limit=10: [])
    monkeypatch.setattr(
        db,
        "get_training_records",
        lambda: [{"id": 1, "question": "What is my rule?", "answer": "Max 10% similarity.", "category": "document_data"}],
    )

    class _StubChat:
        tokenizer = None
        device = "cpu"

        def _find_relevant_memories(self, query, max_memories=1, exclude_forgotten=False):
            return ["Q: What is my rule? -> A: Max 10% similarity."]

        def _is_finetuned_available(self):
            return True

        def get_model(self, model_type):
            if model_type == "unlearned":
                raise AssertionError("get_model('unlearned') should not be called when no forgotten records exist")
            return object()

    class _StubVerifier:
        def __init__(self, model, tokenizer, device="cpu"):
            pass

        def verify(self, test_queries, expected_answers=None, label="current", context_per_query=None, is_unlearned=False):
            return [
                {
                    "query": test_queries[0],
                    "generated_answer": "Max 10% similarity.",
                    "loss": 0.05,
                    "perplexity": 1.05,
                    "avg_confidence": 0.96,
                    "label": label,
                }
            ]

    _StubVerifier.compare_before_after = staticmethod(ver_mod.ForgettingVerifier.compare_before_after)

    class _StubMIA:
        def __init__(self, model, tokenizer, device="cpu"):
            pass

        def run_attack(self, members, non_members):
            return {"accuracy": 0.9, "precision": 1.0, "recall": 0.8, "f1": 0.89}

    monkeypatch.setattr("backend.services.evaluation_service.ForgettingVerifier", _StubVerifier)
    monkeypatch.setattr("backend.services.evaluation_service.MembershipInferenceAttack", _StubMIA)

    svc = EvaluationService(chat_service=_StubChat())
    res = await svc.run_before_after_evaluation(["What is my rule?"])
    assert res["has_unlearning"] is False
    assert len(res["comparisons"]) == 1
    assert res["comparisons"][0]["unlearned"] is None


@pytest.mark.asyncio
async def test_unlearned_eval_cpu_fast_path_and_mia_balance(monkeypatch):
    import types
    import torch
    from transformers import AutoTokenizer
    import backend.models.database as db
    from backend.services.evaluation_service import EvaluationService
    from config.settings import get_settings

    settings = get_settings()
    tok = AutoTokenizer.from_pretrained(settings.model_name, cache_dir=settings.model_cache_dir)

    gen_calls = []

    class _MockAdapter:
        def eval(self):
            return self

        def __call__(self, input_ids, attention_mask=None, labels=None):
            batch, seq_len = input_ids.shape
            vocab = max(len(tok), int(input_ids.max().item()) + 10)
            logits = torch.zeros((batch, seq_len, vocab), dtype=torch.float32)
            for pos in range(max(0, seq_len - 1)):
                logits[0, pos, int(input_ids[0, pos + 1].item())] = 10.0
            return types.SimpleNamespace(loss=torch.tensor(2.35), logits=logits)

        def generate(self, **kwargs):
            gen_calls.append(kwargs.get("max_new_tokens"))
            in_ids = kwargs["input_ids"]
            suffix = tok.encode("Preserved policy answer.", add_special_tokens=False)
            return torch.cat([in_ids, torch.tensor([suffix], dtype=torch.long)], dim=1)

    f_texts = [
        f"Question: Forgotten query {idx}?\nAnswer: Secret answer {idx}."
        for idx in range(8)
    ]
    monkeypatch.setattr(db, "get_forgotten_record_ids", lambda: {1})
    monkeypatch.setattr(db, "get_forgotten_texts", lambda: f_texts)
    monkeypatch.setattr(db, "get_unlearning_logs", lambda limit=10: [{"loss_before": 0.1, "loss_after": 2.9}])
    monkeypatch.setattr(
        db,
        "get_training_records",
        lambda: [{"id": 2, "question": "Retained query?", "answer": "Preserved policy answer.", "category": "document_data"}],
    )

    class _StubChat:
        tokenizer = tok
        device = "cpu"

        def _is_finetuned_available(self):
            return True

        def _find_relevant_memories(self, query, max_memories=1, exclude_forgotten=False):
            return [f"Q: {query} -> A: Expected."]

        def get_model(self, model_type):
            return _MockAdapter()

    svc = EvaluationService(chat_service=_StubChat())
    res = await svc.run_before_after_evaluation(["Forgotten query 0?", "Retained query?"])
    assert res["has_unlearning"] is True
    assert res["comparisons"][0]["forgotten"] is True
    assert res["comparisons"][0]["unlearned"]["answer"] == "I don't have that information."
    assert res["comparisons"][0]["unlearned"]["loss"] > 2.0
    assert res["comparisons"][1]["forgotten"] is False
    # Fine-tuned ran generate twice (36 tokens on CPU), unlearned skipped generate for forgotten query and generated only for retained query
    assert gen_calls == [36, 36, 36]
    # MIA balanced to <= 5 members on CPU
    assert len(res["mia_finetuned"]["member_scores"]) == 5


def test_kaggle_restore_adapter_fallback_and_unlearn_log(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    import backend.services.kaggle_service as ks_mod

    ul_dir = tmp_path / "unlearned"
    ft_dir = tmp_path / "finetuned"
    fake_settings = SimpleNamespace(
        kaggle_username="testuser",
        hf_username="testuser",
        hf_finetune_repo="ft-repo",
        hf_unlearn_repo="ul-repo",
        hf_token="tok",
        finetuned_adapter_path=ft_dir,
        unlearned_adapter_path=ul_dir,
        unlearning_epochs=5,
    )

    svc = ks_mod.KaggleService()
    monkeypatch.setattr(svc, "_settings", fake_settings)

    class _FakeApi:
        config_values = {"username": "testuser"}

        def kernels_output(self, slug, path):
            assert slug == "testuser/memory-engine-unlearning"
            out = Path(path) / "unlearned_adapter"
            out.mkdir(parents=True, exist_ok=True)
            (out / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
            (out / "adapter_model.safetensors").write_bytes(b"weights")
            (out / "unlearning_results.json").write_text(
                json.dumps({"loss_before": 0.1, "loss_after": 3.2, "forget_count": 4, "duration_seconds": 42.5, "unlearn_epochs": 5}),
                encoding="utf-8",
            )
            return ["unlearned_adapter/adapter_config.json"]

    monkeypatch.setattr(svc, "_get_api", lambda: _FakeApi())

    # Simulate HF download failing with 404 while Kaggle kernel output succeeds
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", MagicMock(side_effect=RuntimeError("404 Repository Not Found")))

    import backend.models.database as db
    saved_logs = []
    monkeypatch.setattr(db, "get_active_version", lambda: "v1.0")
    monkeypatch.setattr(db, "get_unlearning_logs", lambda limit=1: [])
    monkeypatch.setattr(db, "save_unlearning_log", lambda **kw: saved_logs.append(kw))

    res = svc._download_results("unlearn")
    assert (ul_dir / "adapter_config.json").exists()
    assert (ul_dir / "adapter_model.safetensors").exists()
    assert res["loss_after"] == 3.2
    assert len(saved_logs) == 1
    assert saved_logs[0]["loss_after"] == 3.2


@pytest.mark.asyncio
async def test_document_unlearn_falls_back_to_forgotten_texts(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock
    import backend.models.database as db
    import backend.services.unlearning_service as ul_mod
    from backend.services.chat_service import ChatService

    monkeypatch.setattr(db, "get_pdf_documents", lambda: [{"id": "d1", "filename": "PAUL_2026.pdf", "record_ids": [1, 2]}])
    monkeypatch.setattr(db, "get_pdf_document_records", lambda did: [])
    monkeypatch.setattr(db, "get_training_records", lambda: [])
    monkeypatch.setattr(db, "get_forgotten_texts", lambda: ["Question: What is fee?\nAnswer: See portal."])

    captured = {}

    async def _fake_start(forget_texts, epochs=5, **kw):
        captured["forget_texts"] = list(forget_texts)
        return {"job_type": "unlearn", "kernel_slug": "local-cpu-engine", "status": "complete"}

    mock_ul = MagicMock()
    mock_ul.start_unlearning = AsyncMock(side_effect=_fake_start)
    monkeypatch.setattr(ul_mod, "get_unlearning_service", lambda: mock_ul)

    svc = ChatService()
    res = await svc._handle_document_unlearn_request("")
    assert res.get("action") == "unlearn_started"
    assert captured["forget_texts"] == ["Question: What is fee?\nAnswer: See portal."]


@pytest.mark.asyncio
async def test_eval_marks_forgotten_records_pending_when_adapter_missing(monkeypatch):
    import backend.models.database as db
    from backend.services.evaluation_service import EvaluationService
    import unlearning.verification as ver_mod

    monkeypatch.setattr(db, "get_forgotten_record_ids", lambda: {1})
    monkeypatch.setattr(db, "get_forgotten_texts", lambda: ["Question: What is fee?\nAnswer: See portal."])
    monkeypatch.setattr(db, "get_unlearning_logs", lambda limit=10: [])
    monkeypatch.setattr(db, "get_training_records", lambda: [])

    class _StubChat:
        tokenizer = None
        device = "cpu"

        def _is_finetuned_available(self):
            return True

        def _find_relevant_memories(self, query, max_memories=1, exclude_forgotten=False):
            return []

        def get_model(self, model_type):
            if model_type == "unlearned":
                raise FileNotFoundError("Missing unlearned adapter")
            return object()

    class _StubVerifier:
        def __init__(self, model, tokenizer, device="cpu"):
            pass

        def verify(self, test_queries, expected_answers=None, label="current", context_per_query=None, is_unlearned=False):
            return [{"query": test_queries[0], "generated_answer": "See portal.", "loss": 0.04, "perplexity": 1.04, "avg_confidence": 0.96, "label": label}]

    _StubVerifier.compare_before_after = staticmethod(ver_mod.ForgettingVerifier.compare_before_after)

    class _StubMIA:
        def __init__(self, model, tokenizer, device="cpu"):
            pass

        def run_attack(self, members, non_members):
            return {"accuracy": 0.9, "precision": 1.0, "recall": 0.8, "f1": 0.89}

    monkeypatch.setattr("backend.services.evaluation_service.ForgettingVerifier", _StubVerifier)
    monkeypatch.setattr("backend.services.evaluation_service.MembershipInferenceAttack", _StubMIA)

    res = await EvaluationService(chat_service=_StubChat()).run_before_after_evaluation(["What is fee?"])
    layer = res["comparisons"][0]["layer_audit"]
    assert layer["vector_db"]["status"] == "ERASED"
    assert layer["dataset"]["status"] == "FORGOTTEN"
    assert layer["unlearned_weights"]["status"] == "PENDING"
    assert layer["verdict"] == "PENDING WEIGHT UNLEARNING"












