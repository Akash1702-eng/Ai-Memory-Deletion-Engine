import json
import os
import sys
import urllib.request
import pytest


def post_chat(msg):
    data = json.dumps({"message": msg, "model_type": "auto"}).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:8001/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_documents():
    with urllib.request.urlopen("http://127.0.0.1:8001/api/pdf/documents", timeout=15) as req:
        return json.loads(req.read().decode("utf-8"))


def run_live_checks():
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")

    print("=== CHECKING PDF DOCUMENTS ===")
    docs = get_documents()
    print(f"Total documents: {len(docs)}")
    for d in docs:
        print(f" * {d['filename']} ({d['page_count']} pages, {d['total_records']} memories)")

    print("\n=== TEST 1: SUMMARIZE DOCUMENT ===")
    res1 = post_chat("Summarize the uploaded PDF document")
    print("Status note:", res1.get("status_note"))
    print("Answer:\n", (res1.get("answer") or "")[:500] + "...")

    print("\n=== TEST 2: DOCUMENT QUESTION COMPREHENSION ===")
    res2 = post_chat("What is discussed in this document?")
    print("Answer:\n", (res2.get("answer") or "")[:400] + "...")

    print("\n=== TEST 3: FINE-TUNE TRIGGER ===")
    res3 = post_chat("fine tune")
    print("Action:", res3.get("action"))
    print("Job Type:", res3.get("job_type"))
    print("Answer:\n", (res3.get("answer") or "")[:500] + "...")

    print("\n=== TEST 4: ALL KNOWLEDGE UPDATE TRIGGER ===")
    res4 = post_chat("update all knowledge to model weights")
    print("Action:", res4.get("action"))
    print("Answer:\n", (res4.get("answer") or "")[:500] + "...")


@pytest.mark.skipif(
    not os.environ.get("RUN_LIVE_INTEGRATION"),
    reason="Live integration test requires RUN_LIVE_INTEGRATION=1 and running server on 127.0.0.1:8001",
)
def test_live_pdf_chat_integration():
    run_live_checks()


if __name__ == "__main__":
    run_live_checks()
