"""API tests: upload protection, rate limiting and page images. No models or index needed."""

from __future__ import annotations

import pymupdf
import pytest
from fastapi.testclient import TestClient

import api.main as api
from docqa.config import Settings
from docqa.schema import Block, Document


def make_pdf(text: str = "Employees get 20 days of annual leave each year.", pages: int = 1) -> bytes:
    pdf = pymupdf.open()
    for _ in range(pages):
        pdf.new_page().insert_text((72, 72), text)
    data = pdf.tobytes()
    pdf.close()
    return data


class FakeRetriever:
    strategy = "section"
    chunks: list = []
    client = None

    def retrieve(self, question, mode=None, k=None):
        return []


class FakePipeline:
    def __init__(self, settings, docs=None):
        self.settings = settings
        self.retriever = FakeRetriever()
        self.docs = docs or {}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "leave.pdf").write_bytes(make_pdf(pages=2))
    settings = Settings(pdf_dir=pdf_dir, admin_api_key="s3cret", max_upload_mb=1, rate_limit_per_minute=0)
    doc = Document("leave", "Leave Policy", "leave.pdf", [Block("x", 1), Block("y", 2)], "x\n\ny", [(0, 1), (3, 4)])
    monkeypatch.setattr(api, "get_settings", lambda: settings)
    monkeypatch.setattr(api, "build_index", lambda *a, **k: {"section": 1})
    monkeypatch.setattr(api, "RAGPipeline", lambda s, client=None: FakePipeline(s, {"leave": doc}))
    monkeypatch.setitem(api.state, "pipeline", FakePipeline(settings, {"leave": doc}))
    api._hits.clear()
    # Not used as a context manager, so the real lifespan (models + index) never runs.
    return TestClient(api.app), settings


def upload(client, data: bytes, name: str = "new.pdf", key: str | None = "s3cret"):
    headers = {"X-API-Key": key} if key else {}
    return client.post("/ingest", files={"file": (name, data, "application/pdf")}, headers=headers)


def test_upload_needs_the_admin_key(setup):
    client, _ = setup
    assert upload(client, make_pdf(), key=None).status_code == 401
    assert upload(client, make_pdf(), key="wrong").status_code == 401


def test_uploads_disabled_without_a_configured_key(setup):
    client, settings = setup
    settings.admin_api_key = ""
    assert upload(client, make_pdf()).status_code == 403


def test_upload_rejects_large_fake_and_duplicate_files(setup):
    client, settings = setup
    original = (settings.pdf_dir / "leave.pdf").read_bytes()
    assert upload(client, b"%PDF-" + b"0" * (2 * 1024 * 1024)).status_code == 413
    assert upload(client, b"MZ\x90\x00 not a pdf").status_code == 400
    assert upload(client, b"%PDF-1.7 broken").status_code == 400
    assert upload(client, make_pdf(), name="notes.txt").status_code == 400
    assert upload(client, make_pdf(), name="leave.pdf").status_code == 409
    assert (settings.pdf_dir / "leave.pdf").read_bytes() == original  # not overwritten


def test_upload_rejects_pdf_without_text(setup):
    client, _ = setup
    pdf = pymupdf.open()
    pdf.new_page()
    assert upload(client, pdf.tobytes()).status_code == 400


def test_valid_upload_is_saved_under_a_safe_name(setup):
    client, settings = setup
    r = upload(client, make_pdf(), name="../../etc/new policy (v2).pdf")
    assert r.status_code == 200, r.text
    assert r.json()["added"] == "new_policy_v2_.pdf"
    assert (settings.pdf_dir / "new_policy_v2_.pdf").is_file()
    assert sorted(p.name for p in settings.pdf_dir.iterdir()) == ["leave.pdf", "new_policy_v2_.pdf"]


def test_rate_limit(setup):
    client, settings = setup
    settings.rate_limit_per_minute = 2
    codes = [client.post("/retrieve", json={"question": "annual leave"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_page_image(setup):
    client, _ = setup
    r = client.get("/documents/leave/pages/2.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png" and r.content[:4] == b"\x89PNG"
    assert client.get("/documents/leave/pages/3.png").status_code == 404
    assert client.get("/documents/nope/pages/1.png").status_code == 404


def test_health_reports_upload_status(setup):
    client, _ = setup
    assert client.get("/health").json()["uploads_enabled"] is True


def test_web_ui_is_served_with_security_headers(setup):
    client, _ = setup
    r = client.get("/")
    assert r.status_code == 200 and "DocQA" in r.text
    assert "script-src 'self'" in r.headers["content-security-policy"]
    assert r.headers["x-frame-options"] == "DENY"
    assert client.get("/app.js").status_code == 200
    assert client.get("/health").status_code == 200  # API routes still win over the static mount
