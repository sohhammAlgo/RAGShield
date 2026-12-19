from fastapi import APIRouter, BackgroundTasks, Depends, status

from app.api.deps import Container, get_container
from app.schemas.evaluation import (BiasCreate, BiasOut, DatasetOut, EvaluationCreate, EvaluationResultOut,
                                    EvaluationRunOut)

router = APIRouter(tags=["evaluations"])
# NOTE: static paths (/datasets, /bias-tests) are declared before /{run_id} so they are not shadowed.


@router.get("/evaluations/datasets", response_model=list[DatasetOut])
def list_datasets(c: Container = Depends(get_container)):
    return c.evaluation.datasets()


@router.post("/evaluations/bias-tests", response_model=BiasOut, status_code=status.HTTP_202_ACCEPTED)
def create_bias(body: BiasCreate, background: BackgroundTasks, c: Container = Depends(get_container)):
    exp = c.evaluation.create_bias(body.model_dump())
    background.add_task(c.evaluation.execute_bias, exp["id"])
    return exp


@router.get("/evaluations/bias-tests", response_model=list[BiasOut])
def list_bias(c: Container = Depends(get_container)):
    return c.evaluation.list_bias()


@router.get("/evaluations/bias-tests/{exp_id}", response_model=BiasOut)
def get_bias(exp_id: str, c: Container = Depends(get_container)):
    return c.evaluation.get_bias(exp_id)


@router.post("/evaluations", response_model=EvaluationRunOut, status_code=status.HTTP_202_ACCEPTED)
def create_run(body: EvaluationCreate, background: BackgroundTasks, c: Container = Depends(get_container)):
    run = c.evaluation.create_run(body.knowledge_base_id, body.dataset_name,
                                  [x.model_dump() for x in body.cases] if body.cases else None, body.top_k)
    background.add_task(c.evaluation.execute_run, run["id"])
    return run


@router.get("/evaluations", response_model=list[EvaluationRunOut])
def list_runs(c: Container = Depends(get_container)):
    return c.evaluation.list_runs()


@router.get("/evaluations/{run_id}", response_model=EvaluationRunOut)
def get_run(run_id: str, c: Container = Depends(get_container)):
    return c.evaluation.get_run(run_id)


@router.get("/evaluations/{run_id}/results", response_model=list[EvaluationResultOut])
def get_results(run_id: str, c: Container = Depends(get_container)):
    return c.evaluation.results(run_id)
