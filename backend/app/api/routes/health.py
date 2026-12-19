from fastapi import APIRouter, Depends

from app.api.deps import Container, get_container

router = APIRouter(tags=["health"])


@router.get("/health")
def health(c: Container = Depends(get_container)) -> dict:
    deps: dict = {}
    try:
        with c.db.connect() as conn:
            conn.execute("SELECT 1")
        deps["sqlite"] = {"ok": True}
    except Exception:
        deps["sqlite"] = {"ok": False}
    try:
        c.store.heartbeat()
        deps["chromadb"] = {"ok": True}
    except Exception:
        deps["chromadb"] = {"ok": False}
    ollama = c.llm.status()
    deps["ollama"] = {"ok": ollama["reachable"] and ollama["model_available"], **ollama}
    # Embedding model is reported by identity only; it is loaded lazily on first use.
    deps["embeddings"] = {"model": c.embedder.model_id}
    core_ok = deps["sqlite"]["ok"] and deps["chromadb"]["ok"]
    status = "ok" if core_ok and deps["ollama"]["ok"] else "degraded" if core_ok else "down"
    return {"status": status, "dependencies": deps}
