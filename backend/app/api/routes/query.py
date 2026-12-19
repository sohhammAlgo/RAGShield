from fastapi import APIRouter, Depends

from app.api.deps import Container, get_container
from app.schemas.api import QueryRequest, QueryResponse

router = APIRouter(tags=["query"])


@router.post("/query", response_model=QueryResponse)
def query(body: QueryRequest, c: Container = Depends(get_container)):
    return c.rag.query(body.knowledge_base_id, body.question, body.top_k, use_cache=not body.bypass_cache)
