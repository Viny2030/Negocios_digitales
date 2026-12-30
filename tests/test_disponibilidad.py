"""Un solo cliente no tiene que poder frenar ni tirar la API para los demás."""

import json
import tracemalloc
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.cases.causal import router as causal_router
from app.cases.dynamic_pricing import router as pricing_router
from app.cases.dynamic_pricing.elasticity import fit_elasticity
from app.cases.experiments import router as experiments_router
from app.cases.lead_match import router as lead_router
from app.cases.lead_match.schemas import SalesRep
from app.cases.smart_route import router as route_router
from app.main import app
from database import get_db

EJEMPLOS = Path(__file__).resolve().parent.parent / "app" / "static" / "ejemplos"


def test_specialties_tiene_tope_de_cantidad():
    with pytest.raises(ValidationError):
        SalesRep(rep_id="r", capacity=1, specialties=["a"] * 101)


def test_specialties_tiene_tope_de_largo():
    with pytest.raises(ValidationError):
        SalesRep(rep_id="r", capacity=1, specialties=["a" * 101])


def test_contexto_con_demasiadas_categorias_no_arma_la_matriz():
    events = [(100.0 + i % 7, 5) for i in range(1000)]
    contexts = [{f"v{j}": f"{j}-{i}" for j in range(5)} for i in range(1000)]

    tracemalloc.start()
    try:
        model = fit_elasticity(events, contexts)
        _, pico = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert model.is_default
    assert "hacen falta al menos 24979 eventos" in model.default_reason
    assert pico < 10 * 1024 * 1024


def _ejemplo(nombre: str) -> dict:
    return json.loads((EJEMPLOS / f"{nombre}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("modulo", "calculo", "ruta", "ejemplo"),
    [
        (pricing_router, "price_skus", "dynamic-pricing/price", "precios"),
        (route_router, "plan_routes", "smart-route/plan-routes", "reparto"),
        (lead_router, "match", "lead-match/match", "leads_nuevos"),
        (experiments_router, "plan", "experiments/plan", "experimento_plan"),
        (experiments_router, "analyze", "experiments/analyze", "experimento_resultado"),
        (causal_router, "estimate_effect", "causal/effects", "descuento"),
        (causal_router, "identify", "causal/dag/identify", "descuento"),
        (lead_router, "train_for_company", "lead-match/train", None),
    ],
)
def test_no_retiene_la_conexion_mientras_calcula(
    client, company_api_key, monkeypatch, modulo, calculo, ruta, ejemplo
):
    headers = {"X-API-Key": company_api_key}
    if ejemplo is None:
        with open(EJEMPLOS / "leads_historico.csv", "rb") as csv:
            subida = client.post("/api/v1/datasets/lead_match", headers=headers, files={"file": ("l.csv", csv)})
        body = {"dataset_id": subida.json()["id"]}
    else:
        body = _ejemplo(ejemplo)
        if calculo == "identify":
            body = {k: body[k] for k in ("dag", "treatment", "outcome")}

    sesiones, con_conexion = [], []
    base_get_db = app.dependency_overrides[get_db]

    def get_db_observado():
        for db in base_get_db():
            sesiones.append(db)
            yield db

    original = getattr(modulo, calculo)

    def calculo_observado(*args, **kwargs):
        con_conexion.append(any(db.in_transaction() for db in sesiones))
        return original(*args, **kwargs)

    app.dependency_overrides[get_db] = get_db_observado
    monkeypatch.setattr(modulo, calculo, calculo_observado)

    respuesta = client.post(f"/api/v1/{ruta}", headers=headers, json=body)

    assert respuesta.status_code == 200, respuesta.text
    assert sesiones
    assert con_conexion == [False]
