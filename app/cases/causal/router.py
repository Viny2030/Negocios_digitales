"""Endpoints de grafos causales."""

from fastapi import APIRouter, Depends, HTTPException

from app.cases.causal.schemas import (
    DagValidateRequest,
    DagValidateResponse,
    IdentifyRequest,
    IdentifyResponse,
)
from app.cases.causal.service import InvalidDagError, identify, validate_dag
from app.models.company import Company
from security import get_current_company

router = APIRouter(prefix="/causal", tags=["causal"])


@router.post("/dag/validate", response_model=DagValidateResponse)
def validate_dag_endpoint(
    payload: DagValidateRequest,
    company: Company = Depends(get_current_company),  # noqa: ARG001 -- autentica/gatea el request
):
    """Revisa que el grafo sea un DAG: variables declaradas, sin repeticiones y sin ciclos.
    Un grafo con problemas responde 200 con `valid: false` y la lista completa."""
    return validate_dag(payload)


@router.post("/dag/identify", response_model=IdentifyResponse)
def identify_endpoint(
    payload: IdentifyRequest,
    company: Company = Depends(get_current_company),  # noqa: ARG001 -- autentica/gatea el request
):
    """Indica si el efecto del tratamiento sobre el resultado se puede estimar con las
    variables observadas y por cuáles hay que ajustar (criterio de puerta trasera). No
    estima el efecto. La respuesta vale lo que valga el grafo: una causa común que no se
    declaró no se puede detectar."""
    try:
        return identify(payload)
    except InvalidDagError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
