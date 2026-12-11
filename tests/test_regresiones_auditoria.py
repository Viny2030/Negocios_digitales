"""Un test por cada defecto que se reprodujo en la auditoría del 11/12/2026."""

import glob
import io
import os

import pytest

from app.cases.dynamic_pricing.elasticity import ElasticityModel
from app.cases.dynamic_pricing.optimizer import optimize_price
from app.cases.dynamic_pricing.schemas import PricingObjective
from config import get_settings

HEADER = "origin,time_on_site_minutes,company_size,converted\n"
CSV_VALIDO = HEADER + "".join(f"ads,{i},{i * 3},{int(i > 20)}\n" for i in range(40))


@pytest.fixture()
def headers(company_api_key):
    return {"X-API-Key": company_api_key}


def _post_json_crudo(client, headers, path, body_text):
    """Manda el cuerpo tal cual: json.dumps no escribiría Infinity/NaN como lo hace un cliente."""
    return client.post(path, content=body_text, headers={**headers, "Content-Type": "application/json"})


def _upload(client, headers, csv_text=CSV_VALIDO):
    resp = client.post(
        "/api/v1/datasets/lead_match",
        headers=headers,
        files={"file": ("leads.csv", io.BytesIO(csv_text.encode()), "text/csv")},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def _borrar_archivos_de_datasets():
    archivos = glob.glob(os.path.join(get_settings().DATASETS_DIR, "**", "*.csv"), recursive=True)
    assert archivos, "el test esperaba al menos un archivo de dataset en disco"
    for path in archivos:
        os.remove(path)


# ---------------------------------------- URL de PostgreSQL


@pytest.mark.parametrize(
    ("url", "esperada"),
    [
        ("postgres://u:p@h:5432/db", "postgresql+psycopg2://u:p@h:5432/db"),
        ("postgresql://u:p@h:5432/db", "postgresql+psycopg2://u:p@h:5432/db"),
        ("postgresql+psycopg://u:p@h/db", "postgresql+psycopg://u:p@h/db"),
        ("sqlite:///./x.db", "sqlite:///./x.db"),
    ],
)
def test_la_url_de_postgres_usa_el_driver_instalado(url, esperada):
    """SQLAlchemy 2.1 eligió psycopg (v3) como driver por defecto de postgresql://, que no
    está instalado: la API y Alembic no arrancaban contra PostgreSQL."""
    from config import Settings

    assert Settings(DATABASE_URL=url).DATABASE_URL == esperada


def test_la_url_resultante_carga_un_driver_instalado():
    from sqlalchemy import create_engine

    from config import Settings

    url = Settings(DATABASE_URL="postgresql://u:p@localhost:1/db").DATABASE_URL
    create_engine(url)  # importa el driver sin conectarse; falla si no está instalado


# ---------------------------------------- Infinity / NaN en la entrada


@pytest.mark.parametrize("valor", ["Infinity", "-Infinity", "NaN"])
@pytest.mark.parametrize(
    ("path", "plantilla"),
    [
        (
            "/api/v1/dynamic-pricing/price",
            '{"skus":[{"sku_id":"a","base_cost":5,"current_price":%s,"stock":3}]}',
        ),
        (
            "/api/v1/smart-route/plan-routes",
            '{"depot":{"lat":0,"lon":0},"stops":[{"stop_id":"s","location":{"lat":0.1,"lon":0},'
            '"demand":1,"time_window_start_min":0,"time_window_end_min":100}],'
            '"vehicles":[{"vehicle_id":"v","capacity":%s}]}',
        ),
        (
            "/api/v1/lead-match/match",
            '{"leads":[{"lead_id":"l","origin":"x","time_on_site_minutes":%s,"company_size":1}],'
            '"reps":[{"rep_id":"r","capacity":1}]}',
        ),
    ],
)
def test_numeros_no_finitos_dan_422(client, headers, path, plantilla, valor):
    """Antes: 500 (LeadMatch con modelo, sklearn) o 200 con null donde el contrato
    promete números (DynamicPricing, SmartRoute)."""
    resp = _post_json_crudo(client, headers, path, plantilla % valor)
    assert resp.status_code == 422, resp.text


def test_infinity_con_modelo_entrenado_da_422_y_no_500(client, headers):
    dataset = _upload(client, headers)
    train = client.post("/api/v1/lead-match/train", headers=headers, json={"dataset_id": dataset["id"]})
    assert train.status_code == 200, train.text
    assert train.json()["promoted"], "el test necesita un modelo vigente para ejercitar sklearn"
    body = (
        '{"leads":[{"lead_id":"l","origin":"ads","time_on_site_minutes":Infinity,"company_size":1}],'
        '"reps":[{"rep_id":"r","capacity":1}]}'
    )
    assert _post_json_crudo(client, headers, "/api/v1/lead-match/match", body).status_code == 422


# ---------------------------------------- Ejemplos publicados en OpenAPI


def _ejemplo_publicado(client, path):
    spec = client.get("/openapi.json").json()
    ref = spec["paths"][path]["post"]["requestBody"]["content"]["application/json"]["schema"]["$ref"]
    return spec["components"]["schemas"][ref.rsplit("/", 1)[-1]]["examples"][0]


@pytest.mark.parametrize(
    ("path", "resultado_util"),
    [
        ("/api/v1/dynamic-pricing/price", lambda r: not r["results"][0]["used_default_elasticity"]),
        ("/api/v1/smart-route/plan-routes", lambda r: r["routes"] and not r["unassigned_stops"]),
        ("/api/v1/lead-match/match", lambda r: len(r["assignments"]) == 3),
    ],
)
def test_el_ejemplo_publicado_funciona(client, headers, path, resultado_util):
    """dashboard.html y /docs arman el pedido de prueba con este ejemplo: antes, sin
    ejemplos, completaban con ceros y textos vacíos que el endpoint rechazaba."""
    resp = client.post(path, headers=headers, json=_ejemplo_publicado(client, path))
    assert resp.status_code == 200, resp.text
    assert resultado_util(resp.json()), resp.text


# ---------------------------------------- DynamicPricing: objetivo volume

# Pendiente casi nula: la demanda apenas cambia con el precio. Con stock chico, el precio
# "que vende todo el stock" tiene un exponente de decenas de miles y math.exp desbordaba.
CASI_INELASTICA = ElasticityModel(intercept=6.908, slope=-0.000217, is_default=False)


def _optimize_volume(stock):
    return optimize_price(
        elasticity=CASI_INELASTICA,
        objective=PricingObjective.volume,
        base_cost=5.0,
        current_price=10.0,
        min_margin_pct=0.15,
        max_daily_variation_pct=0.05,
        stock=stock,
    )


def test_volume_con_pendiente_casi_nula_y_poco_stock_no_desborda():
    # La demanda (~1000) supera por lejos al stock: se usa el precio más alto permitido.
    assert _optimize_volume(stock=1).price == pytest.approx(10.5)


def test_volume_con_pendiente_casi_nula_y_stock_de_sobra_usa_el_piso():
    assert _optimize_volume(stock=10**9).price == pytest.approx(9.5)


def test_volume_endpoint_con_pendiente_casi_nula_responde_200(client, headers):
    eventos = [
        {"price": 10, "quantity_sold": 1000},
        {"price": 10, "quantity_sold": 1000},
        {"price": 1000, "quantity_sold": 999},
        {"price": 1000, "quantity_sold": 999},
    ]
    resp = client.post(
        "/api/v1/dynamic-pricing/price",
        headers=headers,
        json={
            "objective": "volume",
            "skus": [{"sku_id": "a", "base_cost": 5, "current_price": 10, "stock": 1, "purchase_events": eventos}],
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["results"][0]["recommended_price"] == pytest.approx(10.5)


# ---------------------------------------- Datasets: archivo faltante en disco


def test_preview_sin_archivo_da_409_con_instrucciones(client, headers):
    dataset = _upload(client, headers)
    _borrar_archivos_de_datasets()
    resp = client.get(f"/api/v1/datasets/lead_match/{dataset['id']}/preview", headers=headers)
    assert resp.status_code == 409
    assert "PUT" in resp.json()["detail"]


def test_train_sin_archivo_da_409(client, headers):
    dataset = _upload(client, headers)
    _borrar_archivos_de_datasets()
    resp = client.post("/api/v1/lead-match/train", headers=headers, json={"dataset_id": dataset["id"]})
    assert resp.status_code == 409


def test_put_recupera_un_dataset_aunque_se_haya_perdido_la_carpeta(client, headers):
    dataset = _upload(client, headers)
    _borrar_archivos_de_datasets()
    for carpeta in sorted(glob.glob(os.path.join(get_settings().DATASETS_DIR, "*", "*")), reverse=True):
        os.rmdir(carpeta)

    resp = client.put(
        f"/api/v1/datasets/lead_match/{dataset['id']}",
        headers=headers,
        files={"file": ("leads.csv", io.BytesIO(CSV_VALIDO.encode()), "text/csv")},
    )
    assert resp.status_code == 200, resp.text
    preview = client.get(f"/api/v1/datasets/lead_match/{dataset['id']}/preview", headers=headers)
    assert preview.status_code == 200


def test_no_se_ve_el_archivo_faltante_de_otra_empresa(client, headers):
    """El chequeo de archivo corre después del de dueño: otra empresa sigue viendo 404."""
    dataset = _upload(client, headers)
    _borrar_archivos_de_datasets()
    otra = client.post("/api/v1/companies", json={"name": "Otra", "contact_email": "otra@empresa.com"})
    otros_headers = {"X-API-Key": otra.json()["api_key"]}
    resp = client.get(f"/api/v1/datasets/lead_match/{dataset['id']}/preview", headers=otros_headers)
    assert resp.status_code == 404


# ---------------------------------------- Cuotas de almacenamiento


def _csv_distinto(n: int) -> str:
    return HEADER + "".join(f"ads,{i},{i * 3 + n},{int(i > 20)}\n" for i in range(40))


def _subir(client, headers, csv_text):
    return client.post(
        "/api/v1/datasets/lead_match",
        headers=headers,
        files={"file": ("leads.csv", io.BytesIO(csv_text.encode()), "text/csv")},
    )


def _archivos_en_disco():
    return [
        p
        for p in glob.glob(os.path.join(get_settings().DATASETS_DIR, "**", "*"), recursive=True)
        if os.path.isfile(p)
    ]


def test_tope_de_cantidad_de_datasets_por_empresa(client, headers, monkeypatch):
    monkeypatch.setattr(get_settings(), "MAX_DATASETS_PER_COMPANY", 2)
    assert _subir(client, headers, _csv_distinto(1)).status_code == 201
    assert _subir(client, headers, _csv_distinto(2)).status_code == 201

    resp = _subir(client, headers, _csv_distinto(3))
    assert resp.status_code == 409
    assert "máximo de 2 datasets" in resp.json()["detail"]
    assert len(_archivos_en_disco()) == 2  # no quedó el temporal del rechazado

    # Re-subir un archivo idéntico no ocupa lugar nuevo: no choca con la cuota.
    assert _subir(client, headers, _csv_distinto(1)).status_code == 201

    # La cuota es por empresa: otra empresa no se ve afectada.
    otra = client.post("/api/v1/companies", json={"name": "Otra", "contact_email": "otra@empresa.com"})
    assert _subir(client, {"X-API-Key": otra.json()["api_key"]}, _csv_distinto(3)).status_code == 201


def test_tope_de_espacio_por_empresa(client, headers, monkeypatch):
    tamano = len(_csv_distinto(1).encode())
    monkeypatch.setattr(get_settings(), "MAX_DATASET_STORAGE_BYTES_PER_COMPANY", tamano + 10)
    primero = _subir(client, headers, _csv_distinto(1))
    assert primero.status_code == 201

    assert _subir(client, headers, _csv_distinto(2)).status_code == 409
    assert len(_archivos_en_disco()) == 1

    # Reemplazar el mismo dataset no suma: el archivo viejo se pisa.
    resp = client.put(
        f"/api/v1/datasets/lead_match/{primero.json()['id']}",
        headers=headers,
        files={"file": ("leads.csv", io.BytesIO(_csv_distinto(2).encode()), "text/csv")},
    )
    assert resp.status_code == 200, resp.text


# ---------------------------------------- Poda de versiones de modelo


def _crear_versiones(models_dir, ids):
    import model_registry

    for version_id in ids:
        model_registry.save_version(models_dir, 1, "lead_match", version_id, artifacts={}, metrics={})


def test_la_poda_conserva_la_vigente_y_la_mas_nueva(tmp_path):
    import model_registry

    ids = [f"2026010{i}T000000000000Z_logreg" for i in range(1, 7)]
    _crear_versiones(str(tmp_path), ids)
    model_registry.promote(str(tmp_path), 1, "lead_match", ids[0])  # rollback a la más vieja

    borradas = model_registry.prune_versions(str(tmp_path), 1, "lead_match", keep=3)

    assert borradas == ids[1:4]
    quedan = [v["version_id"] for v in model_registry.list_versions(str(tmp_path), 1, "lead_match")]
    assert quedan == [ids[0], ids[4], ids[5]]


def test_la_poda_no_toca_otras_empresas(tmp_path):
    import model_registry

    ids = [f"2026010{i}T000000000000Z_logreg" for i in range(1, 5)]
    _crear_versiones(str(tmp_path), ids)
    model_registry.save_version(str(tmp_path), 2, "lead_match", ids[0], artifacts={}, metrics={})

    model_registry.prune_versions(str(tmp_path), 1, "lead_match", keep=1)

    assert len(model_registry.list_versions(str(tmp_path), 2, "lead_match")) == 1


def test_train_poda_el_historial(client, headers, monkeypatch):
    monkeypatch.setattr(get_settings(), "MAX_MODEL_VERSIONS", 2)
    dataset = _upload(client, headers)
    for _ in range(4):
        resp = client.post("/api/v1/lead-match/train", headers=headers, json={"dataset_id": dataset["id"]})
        assert resp.status_code == 200, resp.text
    versiones = client.get("/api/v1/lead-match/models", headers=headers).json()
    assert len(versiones) == 2
    assert any(v["is_current"] for v in versiones)
    assert versiones[-1]["version_id"] == resp.json()["version_id"]


# ---------------------------------------- Panel de pruebas


def test_el_panel_se_sirve_desde_la_api_sin_api_key(client):
    resp = client.get("/dashboard")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    assert "Panel de Pruebas" in resp.text


def test_el_panel_no_inserta_texto_externo_sin_escapar(client):
    """Las respuestas y los errores van por escapeHtml o syntaxHighlight, nunca crudos."""
    lineas = [linea for linea in client.get("/dashboard").text.splitlines() if "innerHTML" in linea]
    assert lineas
    for linea in lineas:
        assert "e.message" not in linea or "escapeHtml(e.message)" in linea, linea
        assert "JSON.stringify(data" not in linea, linea


# ---------------------------------------- Alta de empresas: email


def test_el_mismo_email_con_otras_mayusculas_da_409(client):
    alta = client.post("/api/v1/companies", json={"name": "A", "contact_email": "Ventas@Empresa.com"})
    assert alta.status_code == 201
    assert alta.json()["contact_email"] == "ventas@empresa.com"
    otra = client.post("/api/v1/companies", json={"name": "B", "contact_email": " VENTAS@empresa.COM "})
    assert otra.status_code == 409


def test_la_base_rechaza_dos_empresas_con_el_mismo_email():
    """Última barrera ante dos altas simultáneas, que pasan las dos el chequeo previo."""
    from sqlalchemy import create_engine
    from sqlalchemy.exc import IntegrityError
    from sqlalchemy.orm import Session

    from app.models.company import Company
    from database import Base

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        for i in range(2):
            db.add(
                Company(name=f"E{i}", contact_email="x@empresa.com", api_key_hash=f"h{i}", api_key_prefix="pk_")
            )
        with pytest.raises(IntegrityError):
            db.commit()


def test_una_carrera_en_el_alta_da_409_y_no_500(client, monkeypatch):
    """Simula la carrera: el chequeo previo no ve a la otra empresa, la base sí."""
    from sqlalchemy.orm import Query

    client.post("/api/v1/companies", json={"name": "A", "contact_email": "carrera@empresa.com"})
    monkeypatch.setattr(Query, "first", lambda self: None)
    resp = client.post("/api/v1/companies", json={"name": "B", "contact_email": "carrera@empresa.com"})
    assert resp.status_code == 409


# ---------------------------------------- Datasets: mensajes de error de la carga


def test_error_inesperado_en_la_carga_no_expone_el_texto_interno(client, headers, monkeypatch):
    from app.api.v1.endpoints import datasets as datasets_router

    def falla(*args, **kwargs):
        raise RuntimeError(r"C:\ruta\interna\del\servidor")

    monkeypatch.setattr(datasets_router, "ingest_dataset", falla)
    resp = client.post(
        "/api/v1/datasets/lead_match",
        headers=headers,
        files={"file": ("leads.csv", io.BytesIO(CSV_VALIDO.encode()), "text/csv")},
    )
    assert resp.status_code == 400
    assert "ruta" not in resp.json()["detail"]


def test_un_csv_mal_formado_sigue_explicando_el_problema(client, headers):
    roto = HEADER + "ads,1,2,0\nads,1,2,0,extra,mas\n"
    resp = client.post(
        "/api/v1/datasets/lead_match",
        headers=headers,
        files={"file": ("leads.csv", io.BytesIO(roto.encode()), "text/csv")},
    )
    assert resp.status_code == 400
    assert "line 3" in resp.json()["detail"]


# ---------------------------------------- Encontrados por las pruebas de propiedades


@pytest.mark.parametrize("campo", ["base_cost", "current_price", "competitor_price"])
@pytest.mark.parametrize("valor", [5e-324, 0.00009, 1.7e308, 1_000_000_001])
def test_precios_fuera_de_rango_dan_422(client, headers, campo, valor):
    """Cerca del máximo de un float el techo de variación daba infinito (scipy -> 500), y con
    costos subnormales los márgenes salían infinitos en la respuesta."""
    sku = {"sku_id": "a", "base_cost": 100, "current_price": 150, "stock": 10, campo: valor}
    resp = client.post("/api/v1/dynamic-pricing/price", headers=headers, json={"skus": [sku]})
    assert resp.status_code == 422, resp.text


def test_precios_en_los_extremos_del_rango_responden_200(client, headers):
    for costo, precio in [(0.0001, 0.0001), (1e9, 1e9)]:
        sku = {"sku_id": "a", "base_cost": costo, "current_price": precio, "stock": 10}
        resp = client.post("/api/v1/dynamic-pricing/price", headers=headers, json={"skus": [sku]})
        assert resp.status_code == 200, resp.text


def test_el_redondeo_no_deja_el_precio_debajo_del_margen_minimo():
    """Piso de margen 0.03125: round() daba 0.0312 y violaba el margen mínimo."""
    from app.cases.dynamic_pricing.schemas import SkuPricingRequest
    from app.cases.dynamic_pricing.service import _price_sku

    sku = SkuPricingRequest(sku_id="a", base_cost=0.025, current_price=0.03, stock=5, min_margin_pct=0.25)
    resultado = _price_sku(sku, PricingObjective.margin)
    assert resultado.recommended_price >= 0.025 * 1.25
    assert resultado.recommended_price == 0.0313


@pytest.mark.parametrize(
    ("campo", "valor"),
    [("time_on_site_minutes", 10_080.01), ("company_size", 10_000_001), ("company_size", 2**63 - 1)],
)
def test_features_de_lead_fuera_de_rango_dan_422(client, headers, campo, valor):
    lead = {"lead_id": "l", "origin": "ads", "time_on_site_minutes": 5, "company_size": 10, campo: valor}
    resp = client.post(
        "/api/v1/lead-match/match",
        headers=headers,
        json={"leads": [lead], "reps": [{"rep_id": "r", "capacity": 1}]},
    )
    assert resp.status_code == 422, resp.text


def test_features_de_lead_en_el_techo_responden_200(client, headers):
    lead = {"lead_id": "l", "origin": "ads", "time_on_site_minutes": 10_080, "company_size": 10_000_000}
    resp = client.post(
        "/api/v1/lead-match/match",
        headers=headers,
        json={"leads": [lead], "reps": [{"rep_id": "r", "capacity": 1}]},
    )
    assert resp.status_code == 200, resp.text


# ---------------------------------------- Mismos topes en el CSV de entrenamiento


def _csv_con(fila_rara: str) -> str:
    """CSV entrenable (señal clara) con una fila distinta al final."""
    filas = "".join(f"ads,{i % 40},{i * 3 + 1},{int(i % 40 > 20)}\n" for i in range(80))
    return HEADER + filas + fila_rara


def _entrenar(client, headers, csv_text):
    dataset = _upload(client, headers, csv_text)
    return client.post("/api/v1/lead-match/train", headers=headers, json={"dataset_id": dataset["id"]})


@pytest.mark.parametrize(
    ("fila", "columna"),
    [
        ("ads,10080.5,10,1\n", "time_on_site_minutes"),
        ("ads,-1,10,1\n", "time_on_site_minutes"),
        ("ads,5,10000001,1\n", "company_size"),
        ("ads,5,-3,1\n", "company_size"),
        ("ads,5,9223372036854775807,1\n", "company_size"),
    ],
)
def test_entrenar_con_valores_fuera_de_rango_da_422_con_la_columna(client, headers, fila, columna):
    """/match rechaza esos valores: el modelo no debe aprender de datos que nunca va a recibir."""
    resp = _entrenar(client, headers, _csv_con(fila))
    assert resp.status_code == 422, resp.text
    detalle = resp.json()["detail"]
    assert columna in detalle
    assert "fuera de rango" in detalle


def test_entrenar_con_valores_en_el_limite_funciona(client, headers):
    resp = _entrenar(client, headers, _csv_con("ads,10080,10000000,1\nads,0,0,0\n"))
    assert resp.status_code == 200, resp.text
