"""Endpoints de grafos causales y estimación de efectos."""

from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Request
from sqlalchemy.orm import Session

from app.cases.causal import storage
from app.cases.causal.effects import EffectNotEstimableError, estimate_effect
from app.cases.causal.schemas import (
    DagValidateRequest,
    DagValidateResponse,
    EffectRequest,
    EffectResponse,
    GraphCreate,
    GraphOut,
    GraphSummary,
    IdentifyRequest,
    IdentifyResponse,
    RunOut,
    RunSummary,
)
from app.cases.causal.service import InvalidDagError, identify, validate_dag
from app.cases.causal.storage import NotFoundError, StorageConflictError
from app.models.company import Company
from app.schemas.common import ID_MAXIMO
from database import get_db
from rate_limit import limiter
from security import get_company_sin_conexion, get_current_company

router = APIRouter(prefix="/causal", tags=["causal"])

ItemId = Annotated[int, Path(ge=1, le=ID_MAXIMO)]
_STATUS = {
    NotFoundError: 404,
    StorageConflictError: 409,
    InvalidDagError: 422,
    EffectNotEstimableError: 422,
}


@contextmanager
def _errors_as_http():
    try:
        yield
    except tuple(_STATUS) as exc:
        raise HTTPException(status_code=_STATUS[type(exc)], detail=str(exc)) from exc


@router.post("/dag/validate", response_model=DagValidateResponse)
def validate_dag_endpoint(
    payload: DagValidateRequest,
    company: Company = Depends(get_company_sin_conexion),  # noqa: ARG001 -- autentica/gatea el request
):
    """Revisa que el grafo sea un DAG: variables declaradas, sin repeticiones y sin ciclos.
    Un grafo con problemas responde 200 con `valid: false` y la lista completa."""
    return validate_dag(payload)


@router.post("/dag/identify", response_model=IdentifyResponse)
def identify_endpoint(
    payload: IdentifyRequest,
    db: Session = Depends(get_db),
    company: Company = Depends(get_current_company),
):
    """Indica si el efecto del tratamiento sobre el resultado se puede estimar con las
    variables observadas y por cuáles hay que ajustar (criterio de puerta trasera). No
    estima el efecto. La respuesta vale lo que valga el grafo: una causa común que no se
    declaró no se puede detectar."""
    with _errors_as_http():
        payload = storage.with_dag(db, company.id, payload)
        db.close()  # el cálculo no usa la base: se devuelve la conexión al pool
        return identify(payload)


@router.post("/effects", response_model=EffectResponse)
@limiter.limit("10/minute")  # con el tamaño máximo son unos 4 s de cálculo
def effects_endpoint(
    request: Request,
    payload: EffectRequest,
    db: Session = Depends(get_db),
    company: Company = Depends(get_current_company),
):
    """Estima el efecto promedio de un tratamiento 0/1, ajustando por lo que indica el grafo.
    Los datos se usan para responder y no se guardan. Con `save: true` queda guardado el
    resultado, con el grafo y los parámetros (ver GET /causal/runs).

    Responde 422 en vez de un número si el efecto no es identificable, si faltan datos o si
    los grupos no son comparables. Leé siempre `diagnostics` y `warnings`: ninguno puede
    descartar una causa común que no esté en el grafo."""
    company_id = company.id
    with _errors_as_http():
        payload = storage.with_dag(db, company_id, payload)
        if payload.save:
            storage.check_run_quota(db, company_id)  # antes de calcular
        db.close()  # el cálculo no usa la base: se devuelve la conexión al pool
        result = estimate_effect(payload)
        if payload.save:
            result.run_id = storage.save_run(db, company_id, payload, result)
        return result


# ---------------------------------------- Lo guardado


@router.post("/graphs", response_model=GraphOut, status_code=201)
def save_graph_endpoint(
    payload: GraphCreate, db: Session = Depends(get_db), company: Company = Depends(get_current_company)
):
    """Guarda un grafo válido para usarlo después con `graph_id`. Un nombre que ya existe crea la
    versión siguiente, y las anteriores no cambian. Si es igual a la última, devuelve esa."""
    with _errors_as_http():
        return storage.save_graph(db, company.id, payload)


@router.get("/graphs", response_model=list[GraphSummary])
def list_graphs_endpoint(db: Session = Depends(get_db), company: Company = Depends(get_current_company)):
    """Todas las versiones guardadas, por nombre y de la más nueva a la más vieja."""
    return storage.list_graphs(db, company.id)


@router.get("/graphs/{graph_id}", response_model=GraphOut)
def get_graph_endpoint(
    graph_id: ItemId, db: Session = Depends(get_db), company: Company = Depends(get_current_company)
):
    with _errors_as_http():
        return storage.get_graph(db, company.id, graph_id)


@router.delete("/graphs/{graph_id}", status_code=204)
def delete_graph_endpoint(
    graph_id: ItemId, db: Session = Depends(get_db), company: Company = Depends(get_current_company)
):
    """Borra una versión, sin vuelta atrás. Responde 409 si alguna estimación guardada la usa."""
    with _errors_as_http():
        storage.delete_graph(db, company.id, graph_id)


@router.get("/runs", response_model=list[RunSummary])
def list_runs_endpoint(db: Session = Depends(get_db), company: Company = Depends(get_current_company)):
    """Las estimaciones guardadas, de la más nueva a la más vieja, sin el detalle."""
    return storage.list_runs(db, company.id)


@router.get("/runs/{run_id}", response_model=RunOut)
def get_run_endpoint(
    run_id: ItemId, db: Session = Depends(get_db), company: Company = Depends(get_current_company)
):
    """Una estimación con el pedido (grafo y parámetros, sin los datos) y la respuesta completa."""
    with _errors_as_http():
        return storage.get_run(db, company.id, run_id)


@router.delete("/runs/{run_id}", status_code=204)
def delete_run_endpoint(
    run_id: ItemId, db: Session = Depends(get_db), company: Company = Depends(get_current_company)
):
    """Borra una estimación guardada, sin vuelta atrás."""
    with _errors_as_http():
        storage.delete_run(db, company.id, run_id)
