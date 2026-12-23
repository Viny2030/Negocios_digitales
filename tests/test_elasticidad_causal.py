"""Elasticidad con ventas en cero y ajustada por contexto. En cada simulación se conoce la
elasticidad real (-2,5) y, con costo 100, el precio óptimo (166,67)."""

import math

import numpy as np
import pytest

from app.cases.dynamic_pricing.elasticity import fit_elasticity

URL = "/api/v1/dynamic-pricing/price"
REAL, COST, OPTIMUM = -2.5, 100.0, 166.67


def _simulate(mean_sales, n, season=0.0, seed=0):
    """`season` > 0: en temporada alta suben a la vez el precio y las ventas."""
    rng = np.random.default_rng(seed)
    high = rng.integers(0, 2, size=n)
    log_price = math.log(200) + 0.2 * season * (high - 0.5) + 0.12 * rng.normal(size=n)
    mean = mean_sales * np.exp(REAL * (log_price - math.log(200)) + 1.2 * season * (high - 0.5))
    events = [(float(np.exp(p)), int(q)) for p, q in zip(log_price, rng.poisson(mean), strict=True)]
    return events, [{"alta": bool(h)} for h in high]


def _median_slope(fit):
    return float(np.median([fit(seed).slope for seed in range(40)]))


@pytest.fixture()
def headers(company_api_key):
    return {"X-API-Key": company_api_key}


def _price(client, headers, events, contexts=None, **changes):
    purchases = [{"price": p, "quantity_sold": q} for p, q in events]
    for purchase, context in zip(purchases, contexts or [], strict=False):
        purchase["context"] = context
    sku = {
        "sku_id": "s",
        "base_cost": COST,
        "current_price": 200,
        "stock": 10**6,
        "max_daily_variation_pct": 0.5,
        "purchase_events": purchases,
    }
    return client.post(URL, headers=headers, json={"skus": [{**sku, **changes}]})


# ---------------------------------------- CAU-02: ventas en cero


def test_con_pocas_ventas_no_subestima_la_elasticidad():
    """Descartando los ceros, la mediana daba -0,93 y se recomendaba el precio máximo."""
    assert _median_slope(lambda s: fit_elasticity(_simulate(1, 120, seed=s)[0])) == pytest.approx(REAL, abs=0.4)


def test_los_dias_sin_ventas_cambian_la_estimacion():
    with_sales = [(100, 8), (110, 6), (120, 1), (130, 1), (140, 1)]
    without_sales = [(120, 0), (130, 0), (130, 0), (140, 0), (140, 0)]
    assert fit_elasticity(with_sales + without_sales).slope < fit_elasticity(with_sales).slope - 2


def test_con_muchas_ventas_coincide_con_la_curva_real():
    model = fit_elasticity(_simulate(1000, 200)[0])
    assert model.slope == pytest.approx(REAL, abs=0.1)
    assert model.expected_quantity(200) == pytest.approx(1000, rel=0.05)


@pytest.mark.parametrize("factor", [1, 1000, 1_000_000])
def test_la_escala_de_las_ventas_no_cambia_la_elasticidad(factor):
    events = [(100, 40 * factor), (110, 31 * factor), (120, 26 * factor), (130, 20 * factor)]
    assert fit_elasticity(events).slope == pytest.approx(
        fit_elasticity([(100, 40), (110, 31), (120, 26), (130, 20)]).slope, rel=1e-4
    )


@pytest.mark.parametrize(
    ("events", "reason"),
    [
        ([], "al menos 4 eventos"),
        ([(100, 5)] * 10, "2 precios distintos"),
        ([(100, 0), (110, 0), (120, 0), (130, 0)], "2 eventos con ventas"),
        ([(100, 1), (110, 0), (120, 0), (130, 0)], "2 eventos con ventas"),
        ([(100, 5), (110, 6), (120, 8), (130, 9)], "no bajan al subir el precio"),
    ],
)
def test_cuando_no_se_puede_estimar_dice_por_que(client, headers, events, reason):
    result = _price(client, headers, events).json()["results"][0]
    assert result["used_default_elasticity"] is True
    assert result["recommended_price"] == 200
    assert result["expected_quantity"] is None
    assert any(c.startswith("sin_datos") and reason in c for c in result["constraints_applied"])


def test_sin_ninguna_venta_sobre_cierto_precio_no_desborda(client, headers):
    resp = _price(client, headers, [(100, 8), (100, 7), (110, 0), (120, 0)])
    assert resp.status_code == 200
    assert resp.json()["results"][0]["recommended_price"] == pytest.approx(115, abs=0.01)  # el piso de margen


# ---------------------------------------- CAU-01: contexto


def test_ajustar_por_temporada_corrige_la_elasticidad():
    assert _median_slope(lambda s: fit_elasticity(_simulate(30, 120, season=1, seed=s)[0])) > -1.3
    assert _median_slope(lambda s: fit_elasticity(*_simulate(30, 120, season=1, seed=s))) == pytest.approx(
        REAL, abs=0.15
    )


def test_el_precio_recomendado_pasa_del_maximo_al_optimo(client, headers):
    events, contexts = _simulate(200, 300, season=1)
    without = _price(client, headers, events).json()["results"][0]
    adjusted = _price(client, headers, events, contexts).json()["results"][0]

    assert without["recommended_price"] > 230
    assert without["adjusted_for"] == []
    assert any(c.startswith("sin_contexto") for c in without["constraints_applied"])

    assert adjusted["recommended_price"] == pytest.approx(OPTIMUM, abs=6)
    assert adjusted["adjusted_for"] == ["alta"]
    assert not any(c.startswith("sin_contexto") for c in adjusted["constraints_applied"])


def test_el_contexto_actual_cambia_la_venta_esperada_y_no_la_elasticidad(client, headers):
    events, contexts = _simulate(200, 300, season=1)
    low, high, average = (
        _price(client, headers, events, contexts, current_context=c).json()["results"][0]
        for c in ({"alta": False}, {"alta": True}, None)
    )
    assert low["elasticity"] == high["elasticity"] == average["elasticity"]
    assert low["expected_quantity"] < average["expected_quantity"] < high["expected_quantity"]
    assert high["expected_quantity"] / low["expected_quantity"] == pytest.approx(math.exp(1.2), rel=0.05)


def test_categorias_y_numeros_juntos():
    rng = np.random.default_rng(5)
    n = 400
    promo, temperature = rng.integers(0, 3, size=n), rng.normal(20, 5, size=n)
    log_price = math.log(200) - 0.15 * promo + 0.1 * rng.normal(size=n)
    mean = 50 * np.exp(REAL * (log_price - math.log(200)) + 0.5 * promo + 0.04 * (temperature - 20))
    events = [(float(np.exp(p)), int(q)) for p, q in zip(log_price, rng.poisson(mean), strict=True)]
    contexts = [
        {"promo": ["ninguna", "descuento", "2x1"][p], "temperatura": float(c)}
        for p, c in zip(promo, temperature, strict=True)
    ]
    model = fit_elasticity(events, contexts)
    assert model.slope == pytest.approx(REAL, abs=0.2)
    assert model.adjusted_for == ("promo", "temperatura")


def test_precio_que_siempre_cambia_con_el_contexto_no_se_puede_separar():
    model = fit_elasticity([(100, 8), (150, 20)] * 10, [{"alta": False}, {"alta": True}] * 10)
    assert model.is_default is True
    assert "junto con el contexto" in model.default_reason


def test_pocos_eventos_para_el_contexto():
    model = fit_elasticity([(100, 9), (110, 7), (120, 6), (130, 4)], [{"x": v} for v in (1, 5, 2, 9)])
    assert model.is_default is True
    assert "al menos 9 eventos" in model.default_reason


def test_una_variable_que_no_cambia_no_molesta():
    events = [(100, 9), (110, 7), (120, 6), (130, 4)]
    constant = fit_elasticity(events, [{"pais": "AR"}] * 4)
    assert constant.slope == pytest.approx(fit_elasticity(events).slope)


def test_categoria_nueva_usa_el_promedio_y_avisa(client, headers):
    events, contexts = _simulate(200, 100, season=1)
    contexts = [{"temporada": "alta" if c["alta"] else "baja"} for c in contexts]
    new = _price(client, headers, events, contexts, current_context={"temporada": "media"}).json()["results"][0]
    average = _price(client, headers, events, contexts).json()["results"][0]
    assert new["expected_quantity"] == average["expected_quantity"]
    assert any(c.startswith("contexto_nuevo") for c in new["constraints_applied"])


@pytest.mark.parametrize(
    ("contexts", "changes", "text"),
    [
        ([{"a": 1}, {"a": 2}, {"a": 3}], {}, "mismas variables"),  # falta en el cuarto evento
        ([{"a": 1}, {"a": 2}, {"a": 3}, {"b": 4}], {}, "mismas variables"),
        ([{"a": 1}, {"a": 2}, {"a": 3}, {"a": "x"}], {}, "mezcla números y textos"),
        ([{"a": 1}] * 4, {"current_context": {"b": 1}}, "mismas variables"),
        ([], {"current_context": {"a": 1}}, "requiere que los purchase_events"),
        ([{f"v{i}": 1 for i in range(11)}] * 4, {}, "at most 10"),
        ([{"a": 1e300}] * 4, {}, "less than or equal"),
    ],
)
def test_contexto_invalido_da_422(client, headers, contexts, changes, text):
    events = [(100, 9), (110, 7), (120, 6), (130, 4)]
    resp = _price(client, headers, events, contexts, **changes)
    assert resp.status_code == 422
    assert text in resp.text


def test_un_pedido_sin_contexto_sigue_siendo_valido(client, headers):
    resp = _price(client, headers, [(140, 30), (150, 22), (160, 15), (170, 9)])
    assert resp.status_code == 200
    assert resp.json()["results"][0]["elasticity"] == pytest.approx(-5.85, abs=0.05)


# ---------------------------------------- margen de error de la elasticidad


@pytest.mark.parametrize(("mean", "n", "extra"), [(60, 60, 0.0), (60, 60, 0.4), (1, 120, 0.0)])
def test_el_intervalo_de_la_elasticidad_contiene_la_real(mean, n, extra):
    inside = []
    for seed in range(300):
        rng = np.random.default_rng(seed)
        log_price = math.log(200) + 0.12 * rng.normal(size=n)
        means = mean * np.exp(-2.5 * (log_price - math.log(200)))
        if extra:
            means = means * rng.gamma(1 / extra, extra, size=n)
        fit = fit_elasticity(list(zip(np.exp(log_price).tolist(), rng.poisson(means).tolist(), strict=True)))
        if not fit.is_default:
            inside.append(fit.ci_95[0] <= -2.5 <= fit.ci_95[1])
    assert len(inside) > 290 and np.mean(inside) >= 0.92


def test_pocos_datos_no_dan_un_intervalo_angosto():
    """Sin ventas por encima de cierto precio el ajuste es casi perfecto, con solo 4 eventos."""
    low, high = fit_elasticity([(100, 8), (100, 7), (110, 0), (120, 0)]).ci_95
    assert high - low > 20


def test_la_respuesta_de_precios_trae_el_margen_y_avisa_si_es_debil(client, headers):
    def price(events):
        sku = {"sku_id": "s", "base_cost": 100, "current_price": 150, "stock": 1000}
        sku["purchase_events"] = [{"price": p, "quantity_sold": q} for p, q in events]
        resp = client.post("/api/v1/dynamic-pricing/price", headers=headers, json={"skus": [sku]})
        return resp.json()["results"][0]

    solid = price([(p, round(400 * (p / 150) ** -2)) for p in range(120, 180, 5)])
    assert solid["elasticity_ci_95"][0] < solid["elasticity"] < solid["elasticity_ci_95"][1] < 0
    weak = price([(140, 9), (150, 3), (160, 7), (150, 8)])
    assert any("estimacion_debil" in c for c in weak["constraints_applied"])
    assert not any("estimacion_debil" in c for c in solid["constraints_applied"])
    assert price([])["elasticity_ci_95"] is None
