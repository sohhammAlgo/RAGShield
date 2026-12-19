from typing import Literal

from fastapi import APIRouter, Depends, Query, Response

from app.api.deps import Container, get_container
from app.schemas.metrics import MetricsOut

router = APIRouter(tags=["metrics"])
Format = Literal["json", "csv"]


def file_response(packed: tuple[str, str, str]) -> Response:
    content, media_type, filename = packed
    return Response(content=content, media_type=media_type, headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.get("/metrics/overview", response_model=MetricsOut)
def overview(c: Container = Depends(get_container)):
    return c.metrics.overview()


@router.get("/metrics/export")
def export_metrics(format: Format = Query("json"), c: Container = Depends(get_container)):
    return file_response(c.reports.metrics_report(format))


@router.get("/evaluations/{run_id}/export")
def export_evaluation(run_id: str, format: Format = Query("json"), c: Container = Depends(get_container)):
    return file_response(c.reports.evaluation_report(run_id, format))


@router.get("/evaluations/bias-tests/{exp_id}/export")
def export_bias(exp_id: str, format: Format = Query("json"), c: Container = Depends(get_container)):
    return file_response(c.reports.bias_report(exp_id, format))


@router.get("/security/runs/{run_id}/export")
def export_security(run_id: str, format: Format = Query("json"), c: Container = Depends(get_container)):
    return file_response(c.reports.security_report(run_id, format))
