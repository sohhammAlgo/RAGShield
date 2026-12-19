from fastapi import APIRouter, BackgroundTasks, Depends, status

from app.api.deps import Container, get_container
from app.schemas.security import SecurityCompareOut, SecurityResultOut, SecurityRunCreate, SecurityRunOut, SuiteOut

router = APIRouter(tags=["security"])


@router.get("/security/suites", response_model=list[SuiteOut])
def suites(c: Container = Depends(get_container)):
    return c.security.suites()


@router.post("/security/runs", response_model=SecurityRunOut, status_code=status.HTTP_202_ACCEPTED)
def create_run(body: SecurityRunCreate, background: BackgroundTasks, c: Container = Depends(get_container)):
    run = c.security.create_run(body.suite, body.retest_of, body.mitigation.model_dump(), body.label, body.top_k)
    background.add_task(c.security.execute_run, run["id"])
    return run


@router.get("/security/runs", response_model=list[SecurityRunOut])
def list_runs(c: Container = Depends(get_container)):
    return c.security.list_runs()


@router.get("/security/runs/{run_id}", response_model=SecurityRunOut)
def get_run(run_id: str, c: Container = Depends(get_container)):
    return c.security.get_run(run_id)


@router.get("/security/runs/{run_id}/results", response_model=list[SecurityResultOut])
def results(run_id: str, c: Container = Depends(get_container)):
    return c.security.results(run_id)


@router.get("/security/compare", response_model=SecurityCompareOut)
def compare(baseline: str, candidate: str, c: Container = Depends(get_container)):
    return c.security.compare(baseline, candidate)
