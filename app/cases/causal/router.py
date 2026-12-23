"""Endpoints de grafos causales y estimación de efectos."""

from fastapi import APIRouter, Depends, HTTPException, Request

from app.cases.causal.effects import EffectNotEstimableError, estimate_effect
from app.cases.causal.schemas import (
    DagValidateRequest,
    DagValidateResponse,
    EffectRequest,
    EffectResponse,
    IdentifyRequest,
    IdentifyResponse,
)
from app.cases.causal.service import InvalidDagError, identify, validate_dag
from app.models.company import Company
from rate_limit import limiter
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


@router.post("/effects", response_model=EffectResponse)
@limiter.limit("10/minute")  # con el tamaño máximo son unos 4 s de cálculo
def effects_endpoint(
    request: Request,
    payload: EffectRequest,
    company: Company = Depends(get_current_company),  # noqa: ARG001 -- autentica/gatea el request
):
    """Estima el efecto promedio de un tratamiento 0/1, ajustando por lo que indica el grafo.
    Los datos se usan para responder y no se guardan.

    Responde 422 en vez de un número si el efecto no es identificable, si faltan datos o si
    los grupos no son comparables. Leé siempre `diagnostics` y `warnings`: ninguno puede
    descartar una causa común que no esté en el grafo."""
    try:
        return estimate_effect(payload)
    except (InvalidDagError, EffectNotEstimableError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
