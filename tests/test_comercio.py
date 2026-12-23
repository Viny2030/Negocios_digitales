"""El comercio simulado: cada archivo se puede enviar tal cual y la API encuentra la verdad con la
que se generó (scripts/generar_comercio.py)."""

import re

import pytest

from scripts import generar_comercio as gc
from scripts import generar_manual as gm

TRUTH = gc.VERDAD


@pytest.fixture()
def send(client, company_api_key):
    def _send(path, name):
        body = client.get(f"/ejemplos/{name}").content
        headers = {"X-API-Key": company_api_key, "Content-Type": "application/json"}
        resp = client.post(f"/api/v1/{path}", headers=headers, content=body)
        assert resp.status_code == 200, resp.text
        return resp.json()

    return _send


@pytest.mark.parametrize("name", gc.archivos())
def test_los_archivos_coinciden_con_el_generador(name):
    saved = (gc.OUT_DIR / name).read_text(encoding="utf-8")
    assert saved == gc.archivos()[name], "Falta correr: python -m scripts.generar_comercio"


@pytest.mark.parametrize("lang", ["es", "en"])
def test_el_manual_enlaza_todos_los_archivos(lang):
    assert set(re.findall(r'href="/ejemplos/([^"]+)"', gm.render(lang))) == set(gc.archivos())


def test_precios(send):
    results = {r["sku_id"]: r for r in send("dynamic-pricing/price", "precios.json")["results"]}
    short = results.pop("aplique-pared")
    assert short["used_default_elasticity"] and short["recommended_price"] == 26_000
    for sku, result in results.items():
        low, high = result["elasticity_ci_95"]
        assert low <= TRUTH["elasticidad"][sku] <= high
    for sku in ("lampara-escritorio", "velador-madera"):
        assert results[sku]["recommended_price"] == pytest.approx(TRUTH["precio_optimo"][sku], rel=0.03)
    assert results["guirnalda-luces"]["recommended_price"] == pytest.approx(7_350)  # tope diario de 5%


def test_sin_contexto_recomienda_al_reves(send):
    results = {r["sku_id"]: r for r in send("dynamic-pricing/price", "precios_sin_contexto.json")["results"]}
    assert TRUTH["precio_optimo"]["velador-madera"] < 14_000 < results["velador-madera"]["recommended_price"]


def test_reparto(send):
    result = send("smart-route/plan-routes", "reparto.json")
    assert result["unassigned_stops"] == [TRUTH["parada_imposible"]]
    assert sum(len(route["stops"]) for route in result["routes"]) == 24


def test_leads(client, company_api_key, send):
    before = send("lead-match/match", "leads_nuevos.json")
    assert before["used_default_scoring"] and len(before["unmatched_leads"]) == 5

    headers = {"X-API-Key": company_api_key}
    csv = client.get("/ejemplos/leads_historico.csv").content
    uploaded = client.post("/api/v1/datasets/lead_match", headers=headers, files={"file": ("l.csv", csv)}).json()
    trained = client.post("/api/v1/lead-match/train", headers=headers, json={"dataset_id": uploaded["id"]})
    assert trained.json()["metrics"]["auc"] > 0.7

    after = send("lead-match/match", "leads_nuevos.json")
    assert not after["used_default_scoring"] and len(after["assignments"]) == 15


def test_descuento(send):
    result = send("causal/effects", "descuento.json")
    low, high = result["ci_95"]
    assert low <= TRUTH["efecto_descuento"] <= high < result["unadjusted_difference"]
    assert result["adjustment_set"] == ["temporada_alta", "tienda"] and not result["warnings"]


def test_experimento(send):
    plan = send("experiments/plan", "experimento_plan.json")
    assert plan["enough_units"] and plan["required_units"] < 56
    result = send("experiments/analyze", "experimento_resultado.json")
    low, high = result["sales_change_ci"]
    assert low <= TRUTH["cambio_ventas_experimento"] <= high
    assert result["verdict"] == "conviene"
    low, high = result["profit_change_ci"]
    assert low <= 0.88 * (22_500 - 12_000) / (19_500 - 12_000) - 1 <= high


def test_no_se_sirve_nada_fuera_de_la_carpeta(client):
    for path in ("../manual.html", "..%2f..%2f..%2fconfig.py", "no-existe.json", ""):
        assert client.get(f"/ejemplos/{path}").status_code in (404, 405)
