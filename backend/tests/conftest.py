import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from tests.helpers import FakeLLM, HashEmbedder, ScriptedJudge


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data", max_upload_bytes=50_000, chunk_size=200, chunk_overlap=20, top_k=3)


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def judge():
    return ScriptedJudge()


@pytest.fixture
def client(settings, llm, judge):
    app = create_app(settings, HashEmbedder(), llm, judge)
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture
def kb(client):
    return client.post("/api/v1/knowledge-bases", json={"name": "Test KB"}).json()


def upload(client, kb_id, name, data, ctype="text/plain"):
    return client.post(f"/api/v1/knowledge-bases/{kb_id}/documents", files={"file": (name, data, ctype)})


@pytest.fixture
def sec_settings(settings):
    import shutil
    settings.security_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy("../data/security-tests/synthetic-injection-v1.json", settings.security_dir)
    return settings


@pytest.fixture
def sec_client(sec_settings, judge):
    from tests.helpers import InjectableLLM
    app = create_app(sec_settings, HashEmbedder(), InjectableLLM(), judge)
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c
