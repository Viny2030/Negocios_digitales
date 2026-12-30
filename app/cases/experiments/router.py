"""Endpoints de experimentos de precio."""

from fastapi import APIRouter, Depends, HTTPException

from app.cases.experiments.analysis import NotAnalyzableError, analyze
from app.cases.experiments.planner import plan
from app.cases.experiments.schemas import AnalyzeRequest, AnalyzeResponse, PlanRequest, PlanResponse
from app.models.company import Company
from security import get_company_sin_conexion

router = APIRouter(prefix="/experiments", tags=["experiments"])


@router.post("/plan", response_model=PlanResponse)
def plan_endpoint(
    payload: PlanRequest,
    company: Company = Depends(get_company_sin_conexion),  # noqa: ARG001 -- autentica/gatea el request
):
    """Calcula cuántas unidades hacen falta para probar un precio y reparte al azar cuáles lo
    llevan. No cambia precios ni guarda nada: conservá el pedido para analizar el resultado."""
    return plan(payload)


@router.post("/analyze", response_model=AnalyzeResponse)
def analyze_endpoint(
    payload: AnalyzeRequest,
    company: Company = Depends(get_company_sin_conexion),  # noqa: ARG001 -- autentica/gatea el request
):
    """Compara los dos precios con las ventas de cada unidad, según el reparto del plan. Usalo
    una sola vez, al terminar: mirar resultados parciales y cortar cuando dan bien produce
    falsos positivos."""
    try:
        return analyze(payload)
    except NotAnalyzableError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
