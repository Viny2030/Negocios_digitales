"""Grafos y estimaciones guardados: versiones, topes, separación entre empresas y qué se guarda."""

import json
import uuid

import numpy as np
import pytest

from app.cases.causal import storage

API = "/api/v1/causal"
DAG = {
    "nodes": [{"name": "z"}, {"name": "t"}, {"name": "y"}],
    "edges": [{"source": "z", "target": "t"}, {"source": "z", "target": "y"}, {"source": "t", "target": "y"}],
}
SMALLER_DAG = {"nodes": [{"name": "t"}, {"name": "y"}], "edges": [{"source": "t", "target": "y"}]}


def _data(n=300, seed=1) -> dict[str, list]:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    t = rng.binomial(1, 1 / (1 + np.exp(-z / 2)))
    return {"z": z.tolist(), "t": t.tolist(), "y": (2 * t + 3 * z + rng.normal(size=n)).tolist()}


def _new_company(client) -> dict:
    email = f"{uuid.uuid4().hex[:10]}@empresa.com"
    resp = client.post("/api/v1/companies", json={"name": "Otra", "contact_email": email})
    return {"X-API-Key": resp.json()["api_key"]}


@pytest.fixture()
def headers(client):
    return _new_company(client)


def _save_graph(client, headers, dag=DAG, name="Ventas"):
    return client.post(f"{API}/graphs", headers=headers, json={"name": name, "dag": dag})


def _estimate(client, headers, **changes):
    payload = {"dag": DAG, "treatment": "t", "outcome": "y", "data": _data(), **changes}
    return client.post(f"{API}/effects", headers=headers, json={k: v for k, v in payload.items() if v is not None})


# ---------------------------------------- GRA-03: grafos


def test_guardar_y_recuperar_un_grafo(client, headers):
    saved = _save_graph(client, headers)
    assert saved.status_code == 201
    body = saved.json()
    assert (body["name"], body["version"]) == ("Ventas", 1)
    assert client.get(f"{API}/graphs/{body['id']}", headers=headers).json() == body
    assert body["dag"]["edges"] == DAG["edges"]


def test_un_cambio_crea_otra_version_y_no_toca_la_anterior(client, headers):
    first = _save_graph(client, headers).json()
    second = _save_graph(client, headers, dag=SMALLER_DAG).json()
    assert second["version"] == 2
    assert client.get(f"{API}/graphs/{first['id']}", headers=headers).json() == first
    listed = client.get(f"{API}/graphs", headers=headers).json()
    assert [(g["name"], g["version"]) for g in listed] == [("Ventas", 2), ("Ventas", 1)]


def test_guardar_el_mismo_grafo_no_lo_repite(client, headers):
    assert _save_graph(client, headers).json() == _save_graph(client, headers).json()
    assert len(client.get(f"{API}/graphs", headers=headers).json()) == 1


def test_un_grafo_invalido_no_se_guarda(client, headers):
    cycle = {
        "nodes": [{"name": "a"}, {"name": "b"}],
        "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "a"}],
    }
    resp = _save_graph(client, headers, dag=cycle)
    assert resp.status_code == 422
    assert "no es válido" in resp.json()["detail"]
    assert client.get(f"{API}/graphs", headers=headers).json() == []


def test_identify_con_un_grafo_guardado_da_lo_mismo(client, headers):
    graph_id = _save_graph(client, headers).json()["id"]
    question = {"treatment": "t", "outcome": "y"}
    by_id = client.post(f"{API}/dag/identify", headers=headers, json={"graph_id": graph_id, **question})
    inline = client.post(f"{API}/dag/identify", headers=headers, json={"dag": DAG, **question})
    assert by_id.status_code == 200
    assert by_id.json() == inline.json()


@pytest.mark.parametrize("graph", [{}, {"dag": DAG, "graph_id": 1}])
@pytest.mark.parametrize("path", ["dag/identify", "effects"])
def test_hay_que_mandar_un_solo_grafo(client, headers, path, graph):
    payload = {"treatment": "t", "outcome": "y", "data": _data(4), **graph}
    resp = client.post(f"{API}/{path}", headers=headers, json=payload)
    assert resp.status_code == 422
    assert "dag o graph_id" in resp.text


def test_borrar_un_grafo(client, headers):
    graph_id = _save_graph(client, headers).json()["id"]
    assert client.delete(f"{API}/graphs/{graph_id}", headers=headers).status_code == 204
    assert client.get(f"{API}/graphs/{graph_id}", headers=headers).status_code == 404


def test_un_grafo_en_uso_no_se_borra(client, headers):
    graph_id = _save_graph(client, headers).json()["id"]
    run_id = _estimate(client, headers, dag=None, graph_id=graph_id, save=True).json()["run_id"]
    assert client.delete(f"{API}/graphs/{graph_id}", headers=headers).status_code == 409
    client.delete(f"{API}/runs/{run_id}", headers=headers)
    assert client.delete(f"{API}/graphs/{graph_id}", headers=headers).status_code == 204


def test_tope_de_grafos(client, headers, monkeypatch):
    monkeypatch.setattr(storage, "MAX_GRAPHS_PER_COMPANY", 1)
    _save_graph(client, headers)
    assert _save_graph(client, headers).status_code == 201  # repetido: no ocupa lugar
    assert _save_graph(client, headers, dag=SMALLER_DAG).status_code == 409
    assert _save_graph(client, _new_company(client)).status_code == 201  # el tope es por empresa


# ---------------------------------------- CAU-05: estimaciones


def test_sin_save_no_se_guarda_nada(client, headers):
    resp = _estimate(client, headers)
    assert resp.status_code == 200
    assert resp.json()["run_id"] is None
    assert client.get(f"{API}/runs", headers=headers).json() == []


def test_la_estimacion_guardada_conserva_pedido_y_respuesta(client, headers):
    graph = _save_graph(client, headers).json()
    response = _estimate(client, headers, dag=None, graph_id=graph["id"], save=True, label="Marzo", seed=7).json()
    run = client.get(f"{API}/runs/{response['run_id']}", headers=headers).json()

    assert {**run["result"], "run_id": run["id"]} == response
    assert (run["label"], run["graph_id"], run["n"]) == ("Marzo", graph["id"], 300)
    assert [run["ci_low"], run["ci_high"]] == response["ci_95"]
    assert run["request"]["dag"] == graph["dag"]
    assert (run["request"]["treatment"], run["request"]["seed"]) == ("t", 7)

    (listed,) = client.get(f"{API}/runs", headers=headers).json()
    assert listed == {k: v for k, v in run.items() if k not in ("request", "result")}


def test_los_datos_no_se_guardan(client, headers):
    data = {**_data(), "documento": ["dato-privado"] * 300}
    run_id = _estimate(client, headers, data=data, save=True).json()["run_id"]
    text = json.dumps(client.get(f"{API}/runs/{run_id}", headers=headers).json())
    assert "dato-privado" not in text
    assert str(data["y"][0]) not in text


def test_se_puede_repetir_una_estimacion_guardada(client, headers):
    first = _estimate(client, headers, save=True, seed=3).json()
    request = client.get(f"{API}/runs/{first['run_id']}", headers=headers).json()["request"]
    again = client.post(f"{API}/effects", headers=headers, json={**request, "data": _data(), "save": True}).json()
    assert {**again, "run_id": None} == {**first, "run_id": None}
    runs = client.get(f"{API}/runs", headers=headers).json()
    assert runs[0]["data_fingerprint"] == runs[1]["data_fingerprint"]


def test_la_huella_depende_solo_de_las_columnas_usadas(client, headers):
    data = _data()
    variants = [
        data,
        {**data, "sobra": [0] * 300},
        {**data, "t": [bool(v) for v in data["t"]]},  # los mismos valores escritos de otra forma
        {**data, "y": [data["y"][0] + 1, *data["y"][1:]]},
    ]
    for variant in variants:
        assert _estimate(client, headers, data=variant, save=True).status_code == 200
    last, booleans, extra, original = (
        r["data_fingerprint"] for r in client.get(f"{API}/runs", headers=headers).json()
    )
    assert original == extra == booleans != last


def test_un_pedido_rechazado_no_se_guarda(client, headers):
    assert _estimate(client, headers, data=_data(20), save=True).status_code == 422
    assert client.get(f"{API}/runs", headers=headers).json() == []


def test_tope_de_estimaciones_se_revisa_antes_de_calcular(client, headers, monkeypatch):
    monkeypatch.setattr(storage, "MAX_RUNS_PER_COMPANY", 1)
    run_id = _estimate(client, headers, save=True).json()["run_id"]
    monkeypatch.setattr("app.cases.causal.router.estimate_effect", lambda _p: pytest.fail("no debía calcular"))
    assert _estimate(client, headers, save=True).status_code == 409
    monkeypatch.undo()
    assert client.delete(f"{API}/runs/{run_id}", headers=headers).status_code == 204
    assert client.get(f"{API}/runs", headers=headers).json() == []


# ---------------------------------------- Separación entre empresas y valores raros


def test_una_empresa_no_ve_ni_usa_lo_de_otra(client, headers):
    graph_id = _save_graph(client, headers).json()["id"]
    run_id = _estimate(client, headers, save=True).json()["run_id"]
    other = _new_company(client)

    assert client.get(f"{API}/graphs", headers=other).json() == []
    assert client.get(f"{API}/runs", headers=other).json() == []
    for path in (f"graphs/{graph_id}", f"runs/{run_id}"):
        assert client.get(f"{API}/{path}", headers=other).status_code == 404
        assert client.delete(f"{API}/{path}", headers=other).status_code == 404
        assert client.get(f"{API}/{path}", headers=headers).status_code == 200
    assert _estimate(client, other, dag=None, graph_id=graph_id).status_code == 404
    question = {"graph_id": graph_id, "treatment": "t", "outcome": "y"}
    assert client.post(f"{API}/dag/identify", headers=other, json=question).status_code == 404
    assert _save_graph(client, other).json()["version"] == 1


@pytest.mark.parametrize("path", ["graphs", "graphs/1", "runs", "runs/1"])
def test_requieren_api_key(client, path):
    assert client.get(f"{API}/{path}").status_code == 401


@pytest.mark.parametrize("item_id", [0, -1, 2**31, 10**30])
def test_ids_imposibles_dan_422(client, headers, item_id):
    for kind in ("graphs", "runs"):
        assert client.get(f"{API}/{kind}/{item_id}", headers=headers).status_code == 422
    assert _estimate(client, headers, dag=None, graph_id=item_id).status_code == 422


@pytest.mark.parametrize("name", ["", "   ", "a\x00b", "x" * 101, "\ud800"])
def test_nombres_que_la_base_no_admite_dan_422(client, headers, name):
    body = json.dumps({"name": name, "dag": DAG})
    resp = client.post(f"{API}/graphs", headers={**headers, "Content-Type": "application/json"}, content=body)
    assert resp.status_code == 422


def test_dos_pedidos_simultaneos_no_repiten_la_version(client, headers, monkeypatch):
    """El segundo calcula la misma versión que el primero; la base la rechaza y se pide reintentar."""
    _save_graph(client, headers)
    real_count = storage._count

    def someone_else_saves_first(db, model, company_id):
        from app.models.causal import CausalGraph

        total = real_count(db, model, company_id)
        db.add(CausalGraph(company_id=company_id, name="Ventas", version=2, definition="{}"))
        db.commit()
        return total

    monkeypatch.setattr(storage, "_count", someone_else_saves_first)
    resp = _save_graph(client, headers, dag=SMALLER_DAG)
    assert resp.status_code == 409
    assert "Reintentá" in resp.json()["detail"]
