from fastapi import APIRouter, BackgroundTasks, Depends, Response, UploadFile, status

from app.api.deps import Container, get_container
from app.schemas.api import DocumentOut, KnowledgeBaseCreate, KnowledgeBaseOut

router = APIRouter(tags=["knowledge-bases"])


@router.post("/knowledge-bases", response_model=KnowledgeBaseOut, status_code=status.HTTP_201_CREATED)
def create_kb(body: KnowledgeBaseCreate, c: Container = Depends(get_container)):
    return c.kbs.create(body.name, body.description, body.chunk_size, body.chunk_overlap)


@router.get("/knowledge-bases", response_model=list[KnowledgeBaseOut])
def list_kbs(c: Container = Depends(get_container)):
    return c.kbs.list()


@router.get("/knowledge-bases/{kb_id}", response_model=KnowledgeBaseOut)
def get_kb(kb_id: str, c: Container = Depends(get_container)):
    return c.kbs.get(kb_id)


@router.delete("/knowledge-bases/{kb_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_kb(kb_id: str, c: Container = Depends(get_container)):
    c.kbs.delete(kb_id)
    return Response(status_code=204)


@router.post("/knowledge-bases/{kb_id}/documents", response_model=DocumentOut, status_code=status.HTTP_202_ACCEPTED)
def upload_document(kb_id: str, file: UploadFile, background: BackgroundTasks, c: Container = Depends(get_container)):
    """Validates and stores the file, then indexes it in the background. Poll GET /documents/{id} (or the list) for status."""
    content = file.file.read(c.settings.max_upload_bytes + 1)  # the body-size middleware already bounds the request
    doc = c.ingestion.register(kb_id, file.filename or "", content)
    background.add_task(c.ingestion.process, doc["id"])
    return doc


@router.get("/knowledge-bases/{kb_id}/documents", response_model=list[DocumentOut])
def list_documents(kb_id: str, c: Container = Depends(get_container)):
    return c.ingestion.list(kb_id)


@router.get("/documents/{doc_id}", response_model=DocumentOut)
def get_document(doc_id: str, c: Container = Depends(get_container)):
    return c.ingestion.get(doc_id)


@router.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(doc_id: str, c: Container = Depends(get_container)):
    c.ingestion.delete(doc_id)
    return Response(status_code=204)
