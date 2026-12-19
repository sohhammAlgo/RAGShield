from fastapi import APIRouter, Depends

from app.api.deps import Container, get_container
from app.schemas.cache import CacheClearIn, CacheClearOut, CacheConfigOut, CacheConfigUpdate, CacheEntryOut, CacheStatsOut

router = APIRouter(tags=["cache"])


@router.get("/cache/config", response_model=CacheConfigOut)
def get_config(c: Container = Depends(get_container)):
    return c.cache_service.get_config()


@router.patch("/cache/config", response_model=CacheConfigOut)
def update_config(body: CacheConfigUpdate, c: Container = Depends(get_container)):
    return c.cache_service.update_config(**body.model_dump())


@router.get("/cache/stats", response_model=CacheStatsOut)
def stats(c: Container = Depends(get_container)):
    return c.cache_service.stats()


@router.get("/cache/entries", response_model=list[CacheEntryOut])
def entries(c: Container = Depends(get_container)):
    return c.cache_service.entries()


@router.post("/cache/clear", response_model=CacheClearOut)
def clear(body: CacheClearIn, c: Container = Depends(get_container)):
    return {"removed": c.cache_service.clear(body.knowledge_base_id)}
