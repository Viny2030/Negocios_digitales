"""Guarda y recupera los grafos y las estimaciones de cada empresa. Toda consulta filtra por
empresa: un id ajeno se responde igual que uno inexistente."""

import hashlib
import json
from typing import TypeVar

from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.cases.causal.estimation import METHOD_VERSION
from app.cases.causal.schemas import (
    CausalDag,
    DagValidateRequest,
    EffectRequest,
    EffectResponse,
    GraphCreate,
    GraphOut,
    RunOut,
    RunSummary,
    UsesDag,
)
from app.cases.causal.service import InvalidDagError, validate_dag
from app.models.causal import CausalGraph, CausalRun

MAX_GRAPHS_PER_COMPANY = 200
MAX_RUNS_PER_COMPANY = 500

_Request = TypeVar("_Request", bound=UsesDag)


class NotFoundError(LookupError):
    """No existe, o es de otra empresa."""


class StorageConflictError(RuntimeError):
    """No se puede guardar o borrar en el estado actual."""


def _get(db: Session, model, company_id: int, item_id: int, label: str):
    item = db.query(model).filter(model.id == item_id, model.company_id == company_id).first()
    if item is None:
        raise NotFoundError(f"No se encontró {label}")
    return item


def _count(db: Session, model, company_id: int) -> int:
    return db.query(func.count(model.id)).filter(model.company_id == company_id).scalar()


# ---------------------------------------- Grafos


def _graph_out(graph: CausalGraph) -> GraphOut:
    return GraphOut(
        id=graph.id,
        name=graph.name,
        version=graph.version,
        created_at=graph.created_at,
        dag=CausalDag.model_validate_json(graph.definition),
    )


def save_graph(db: Session, company_id: int, payload: GraphCreate) -> GraphOut:
    """Guarda el grafo como la versión siguiente de ese nombre. Si es igual a la última, devuelve
    esa en vez de repetirla."""
    review = validate_dag(DagValidateRequest(**payload.dag.model_dump()))
    if not review.valid:
        raise InvalidDagError("El grafo no es válido. " + " ".join(p.message for p in review.problems))

    definition = payload.dag.model_dump_json()
    latest = (
        db.query(CausalGraph)
        .filter(CausalGraph.company_id == company_id, CausalGraph.name == payload.name)
        .order_by(CausalGraph.version.desc())
        .first()
    )
    if latest is not None and latest.definition == definition:
        return _graph_out(latest)
    if _count(db, CausalGraph, company_id) >= MAX_GRAPHS_PER_COMPANY:
        raise StorageConflictError(
            f"Se llegó al tope de {MAX_GRAPHS_PER_COMPANY} versiones de grafos. Borrá las que no uses."
        )

    graph = CausalGraph(
        company_id=company_id,
        name=payload.name,
        version=latest.version + 1 if latest else 1,
        definition=definition,
    )
    db.add(graph)
    try:
        db.commit()
    except IntegrityError as exc:
        # Dos pedidos simultáneos calcularon la misma versión: la base deja pasar uno solo.
        db.rollback()
        raise StorageConflictError("Otro pedido guardó una versión de este grafo a la vez. Reintentá.") from exc
    return _graph_out(graph)


def list_graphs(db: Session, company_id: int) -> list[CausalGraph]:
    return (
        db.query(CausalGraph)
        .filter(CausalGraph.company_id == company_id)
        .order_by(CausalGraph.name, CausalGraph.version.desc())
        .all()
    )


def get_graph(db: Session, company_id: int, graph_id: int) -> GraphOut:
    return _graph_out(_get(db, CausalGraph, company_id, graph_id, "el grafo"))


def delete_graph(db: Session, company_id: int, graph_id: int) -> None:
    graph = _get(db, CausalGraph, company_id, graph_id, "el grafo")
    in_use = "Hay estimaciones guardadas que usan este grafo. Borralas primero."
    if db.query(CausalRun.id).filter(CausalRun.graph_id == graph.id).first():
        raise StorageConflictError(in_use)
    db.delete(graph)
    try:
        db.commit()
    except IntegrityError as exc:
        # Se guardó una estimación entre la consulta y el borrado.
        db.rollback()
        raise StorageConflictError(in_use) from exc


def with_dag(db: Session, company_id: int, payload: _Request) -> _Request:
    """El mismo pedido con el grafo cargado, si vino por `graph_id`."""
    if payload.graph_id is None:
        return payload
    return payload.model_copy(update={"dag": get_graph(db, company_id, payload.graph_id).dag})


# ---------------------------------------- Estimaciones


def _fingerprint(request: EffectRequest, columns: list[str]) -> str:
    """Huella de las columnas usadas. 1, 1.0 y true cuentan como el mismo valor."""
    used = {
        name: [v if v is None or isinstance(v, str) else float(v) for v in request.data[name]]
        for name in sorted(set(columns))
    }
    return hashlib.sha256(json.dumps(used, separators=(",", ":")).encode()).hexdigest()


def check_run_quota(db: Session, company_id: int) -> None:
    if _count(db, CausalRun, company_id) >= MAX_RUNS_PER_COMPANY:
        raise StorageConflictError(
            f"Se llegó al tope de {MAX_RUNS_PER_COMPANY} estimaciones guardadas. Borrá las que no uses."
        )


def save_run(db: Session, company_id: int, request: EffectRequest, result: EffectResponse) -> int:
    control = request.negative_control_outcome
    columns = [request.treatment, request.outcome, *result.adjustment_set, *([control] if control else [])]
    run = CausalRun(
        company_id=company_id,
        graph_id=request.graph_id,
        label=request.label,
        treatment=request.treatment,
        outcome=request.outcome,
        ate=result.ate,
        ci_low=result.ci_95[0],
        ci_high=result.ci_95[1],
        n=result.n,
        warning_count=len(result.warnings),
        data_fingerprint=_fingerprint(request, columns),
        method_version=METHOD_VERSION,
        request=request.model_dump_json(exclude={"data", "save", "label", "graph_id"}),
        result=result.model_dump_json(exclude={"run_id"}),
    )
    db.add(run)
    try:
        db.commit()
    except IntegrityError as exc:
        # El grafo se borró mientras se calculaba.
        db.rollback()
        raise StorageConflictError("El grafo se borró durante el cálculo: la estimación no se guardó.") from exc
    return run.id


_SUMMARY_COLUMNS = [getattr(CausalRun, name) for name in RunSummary.model_fields]


def list_runs(db: Session, company_id: int) -> list:
    return (
        db.query(*_SUMMARY_COLUMNS).filter(CausalRun.company_id == company_id).order_by(CausalRun.id.desc()).all()
    )


def get_run(db: Session, company_id: int, run_id: int) -> RunOut:
    run = _get(db, CausalRun, company_id, run_id, "la estimación")
    summary = {name: getattr(run, name) for name in RunSummary.model_fields}
    return RunOut(**summary, request=json.loads(run.request), result=json.loads(run.result))


def delete_run(db: Session, company_id: int, run_id: int) -> None:
    db.delete(_get(db, CausalRun, company_id, run_id, "la estimación"))
    db.commit()
