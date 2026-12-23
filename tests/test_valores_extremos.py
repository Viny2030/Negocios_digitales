"""Valores fuera de rango que terminaban en un 500 (auditoría del 23/12/2026) y la IP del
cliente detrás de un proxy."""

import io
import json

import pytest
from fastapi import Request

from app.schemas.common import ID_MAXIMO
from rate_limit import client_ip
from rate_limit import settings as rate_limit_settings

ENORME = 10**400
EVENTOS = [{"price": p, "quantity_sold": q} for p, q in [(140, 30), (150, 22), (160, 15), (170, 9)]]


@pytest.fixture()
def headers(company_api_key):
    return {"X-API-Key": company_api_key}


def _precio(client, headers, **cambios):
    sku = {"sku_id": "s", "base_cost": 100, "current_price": 150, "stock": 10, "purchase_events": EVENTOS}
    return client.post("/api/v1/dynamic-pricing/price", headers=headers, json={"skus": [{**sku, **cambios}]})


@pytest.mark.parametrize(
    "cambios", [{"stock": ENORME}, {"purchase_events": [{"price": 1, "quantity_sold": ENORME}]}]
)
def test_unidades_enormes_dan_422(client, headers, cambios):
    assert _precio(client, headers, **cambios).status_code == 422


def test_precio_muy_lejos_de_los_observados_no_desborda(client, headers):
    empinada = [(1000, 1_000_000), (1000.1, 1000), (1000.2, 100), (1000.3, 1)]
    resp = _precio(
        client,
        headers,
        base_cost=0.01,
        current_price=0.02,
        purchase_events=[{"price": p, "quantity_sold": q} for p, q in empinada],
    )
    assert resp.status_code == 200
    assert resp.json()["results"][0]["expected_quantity"] <= 10


@pytest.mark.parametrize("campo", ["time_window_start_min", "time_window_end_min"])
def test_ventana_horaria_enorme_da_422(client, headers, campo):
    parada = {"stop_id": "a", "location": {"lat": 0, "lon": 0}, "demand": 1}
    ventana = {"time_window_start_min": 0, "time_window_end_min": ENORME + 1, campo: ENORME}
    resp = client.post(
        "/api/v1/smart-route/plan-routes",
        headers=headers,
        json={
            "depot": {"lat": 0, "lon": 0},
            "stops": [{**parada, **ventana}],
            "vehicles": [{"vehicle_id": "v", "capacity": 5}],
        },
    )
    assert resp.status_code == 422


@pytest.mark.parametrize("dataset_id", [0, -1, ID_MAXIMO + 1, 2**70])
def test_dataset_id_fuera_de_rango_da_422(client, headers, dataset_id):
    base = f"/api/v1/datasets/lead_match/{dataset_id}"
    archivo = {"file": ("a.csv", b"lead_id,origin\n1,a\n")}
    respuestas = [
        client.post("/api/v1/lead-match/train", headers=headers, json={"dataset_id": dataset_id}),
        client.get(f"{base}/preview", headers=headers),
        client.post(f"{base}/activate", headers=headers),
        client.put(base, headers=headers, files=archivo),
        client.delete(base, headers=headers),
    ]
    assert [r.status_code for r in respuestas] == [422] * 5


def test_el_mayor_id_posible_da_404(client, headers):
    assert client.delete(f"/api/v1/datasets/lead_match/{ID_MAXIMO}", headers=headers).status_code == 404


def test_preview_muestra_infinitos_como_texto(client, headers):
    csv = b"lead_id,time_on_site_minutes\n1,inf\n2,-inf\n3,5.5\n4,\n"
    subida = client.post(
        "/api/v1/datasets/lead_match", headers=headers, files={"file": ("i.csv", io.BytesIO(csv), "text/csv")}
    )
    resp = client.get(f"/api/v1/datasets/lead_match/{subida.json()['id']}/preview", headers=headers)
    assert resp.status_code == 200
    assert [fila["time_on_site_minutes"] for fila in resp.json()["rows"]] == ["inf", "-inf", 5.5, ""]


def test_nombre_con_caracter_nulo_da_422(client):
    resp = client.post("/api/v1/companies", json={"name": "a\x00b", "contact_email": "n@empresa.com"})
    assert resp.status_code == 422


# ---------------------------------------- IP del cliente


def _pedido(**cabeceras) -> Request:
    crudas = [(k.replace("_", "-").encode(), v.encode()) for k, v in cabeceras.items()]
    return Request({"type": "http", "headers": crudas, "client": ("10.0.0.1", 1)})


def test_usa_el_header_configurado(monkeypatch):
    monkeypatch.setattr(rate_limit_settings, "CLIENT_IP_HEADER", "X-Real-IP")
    assert client_ip(_pedido(x_real_ip="2.2.2.2", x_forwarded_for="6.6.6.6")) == "2.2.2.2"
    assert client_ip(_pedido(x_real_ip="2001:DB8::1")) == "2001:db8::1"


@pytest.mark.parametrize("valor", ["", "no-es-una-ip", "1.1.1.1, 2.2.2.2"])
def test_un_header_sin_una_ip_valida_no_se_usa(monkeypatch, valor):
    """Si se aceptara cualquier texto, inventar uno distinto en cada pedido saltearía el límite."""
    monkeypatch.setattr(rate_limit_settings, "CLIENT_IP_HEADER", "X-Real-IP")
    assert client_ip(_pedido(x_real_ip=valor)) == "10.0.0.1"


def test_sin_configurar_se_ignora_x_real_ip():
    assert client_ip(_pedido(x_real_ip="2.2.2.2")) == "10.0.0.1"


def test_el_limite_de_altas_es_por_cliente_y_no_por_proxy(client, monkeypatch):
    monkeypatch.setattr(rate_limit_settings, "CLIENT_IP_HEADER", "X-Real-IP")
    monkeypatch.setattr(rate_limit_settings, "REGISTRATION_RATE_LIMIT", "1/minute")

    def alta(n, ip):
        datos = {"name": "E", "contact_email": f"e{n}@empresa.com"}
        return client.post("/api/v1/companies", json=datos, headers={"X-Real-IP": ip}).status_code

    assert [alta(1, "1.1.1.1"), alta(2, "1.1.1.1"), alta(3, "2.2.2.2")] == [201, 429, 201]


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("companies", {"name": "\ud800", "contact_email": "a@empresa.com"}),
        (
            "dynamic-pricing/price",
            {"skus": [{"sku_id": "\ud800", "base_cost": 1, "current_price": 2, "stock": 1}]},
        ),
        ("smart-route/plan-routes", {"stops": [{"stop_id": "\ud800"}]}),
        ("lead-match/match", {"leads": [{"lead_id": "\ud800"}]}),
        ("experiments/plan", {"units": [{"unit_id": "\ud800"}]}),
        ("causal/effects", {"data": {"z": ["\ud800"], "t": [1]}}),
        ("causal/dag/validate", {"nodes": [{"name": "a", "\ud800": 1}, {"observed": True, "\ud800": 1}]}),
    ],
)
def test_medio_caracter_unicode_da_422(client, headers, path, body):
    """El 422 repite el valor recibido, y no se podía escribir en la respuesta: daba 500."""
    resp = client.post(
        f"/api/v1/{path}", headers={**headers, "Content-Type": "application/json"}, content=json.dumps(body)
    )
    assert resp.status_code == 422
    assert path == "causal/dag/validate" or "unicode" in resp.text.lower()
