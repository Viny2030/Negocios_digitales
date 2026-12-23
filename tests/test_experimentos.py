"""Experimentos de precio. Las simulaciones conocen el efecto
real: se controla cuántas veces se lo detecta y cuántas se ve uno que no existe."""

import math

import numpy as np
import pytest

from app.cases.experiments.analysis import analyze
from app.cases.experiments.planner import assign, plan
from app.cases.experiments.schemas import EJEMPLO_PLAN, AnalyzeRequest, PlanRequest

BASE = "/api/v1/experiments"


@pytest.fixture()
def headers(company_api_key):
    return {"X-API-Key": company_api_key}


def _request(units=40, strata=None, **changes):
    listed = [{"unit_id": f"u{i}", **({"stratum": f"e{i % strata}"} if strata else {})} for i in range(units)]
    baseline = [int(v) for v in np.random.default_rng(1).poisson(40, 60)]
    return {
        "base_cost": 100,
        "current_price": 150,
        "test_price": 165,
        "units": listed,
        "baseline_sales": baseline,
        **changes,
    }


def _sales(request, ratio=1.0, mean=40.0, seed=0, extra=0.0):
    """Ventas simuladas: con el precio de prueba se multiplican por `ratio`."""
    rng = np.random.default_rng(seed)
    assignment = assign(PlanRequest(**request))
    means = np.array([mean * (ratio if a.price != request["current_price"] else 1) for a in assignment])
    if extra:
        means = means * rng.gamma(1 / extra, extra, size=len(means))
    return [
        {"unit_id": a.unit_id, "quantity_sold": int(q)}
        for a, q in zip(assignment, rng.poisson(means), strict=True)
    ]


def _analyze(request, sales):
    return analyze(AnalyzeRequest(plan=request, sales=sales))


# ---------------------------------------- reparto


@pytest.mark.parametrize(("units", "strata"), [(20, None), (41, None), (56, 7), (53, 7), (30, 15)])
def test_reparte_por_mitades_en_total_y_en_cada_estrato(units, strata):
    for seed in range(20):
        assignment = assign(PlanRequest(**_request(units, strata, seed=seed)))
        for stratum in {None, *(a.stratum for a in assignment)}:
            groups = [a.group.value for a in assignment if stratum is None or a.stratum == stratum]
            assert abs(groups.count("prueba") - groups.count("control")) <= 1


def test_cada_unidad_tiene_la_misma_probabilidad_de_cada_precio():
    draws = [[a.price == 165 for a in assign(PlanRequest(**_request(21, 3, seed=s)))] for s in range(600)]
    assert np.abs(np.mean(draws, axis=0) - 0.5).max() < 0.09


def test_el_reparto_de_un_pedido_no_puede_cambiar():
    """/analyze lo reconstruye: si este valor cambia, los experimentos en curso dan mal."""
    groups = "".join("P" if a.price == 165 else "c" for a in assign(PlanRequest(**EJEMPLO_PLAN)))
    assert groups == "PPPPcPcPcPPPPcccPcccPcPccPPcccccPcccPPccPPPccPccPPPcPPcP"


# ---------------------------------------- tamaño


def test_mas_unidades_si_el_cambio_es_mas_chico_o_se_pide_mas_seguridad():
    def required(**changes):
        return plan(PlanRequest(**_request(**changes))).required_units

    base = required(detectable_change_pct=-0.1)
    assert required(detectable_change_pct=-0.05) > 3 * base
    assert required(detectable_change_pct=-0.1, power=0.95) > base
    assert required(detectable_change_pct=-0.1, alpha=0.01) > base


def test_sin_cambio_pedido_usa_el_que_deja_la_ganancia_igual():
    result = plan(PlanRequest(**_request()))
    assert result.break_even_change_pct == pytest.approx(50 / 65 - 1, abs=1e-4)
    assert result.detectable_change_pct == result.break_even_change_pct


def test_avisa_si_las_unidades_no_alcanzan_y_dice_que_se_puede_detectar():
    result = plan(PlanRequest(**_request(20, detectable_change_pct=-0.03)))
    assert not result.enough_units and result.required_units > 20
    assert -0.3 < result.achievable_change_pct < -0.03
    assert "Hacen falta" in result.warnings[0]
    again = plan(PlanRequest(**_request(20, detectable_change_pct=result.achievable_change_pct)))
    assert again.enough_units


def test_con_casi_ninguna_venta_no_promete_nada():
    result = plan(PlanRequest(**_request(20, baseline_sales=[0] * 40 + [1])))
    assert result.achievable_change_pct is None and not result.enough_units


# ---------------------------------------- validez


@pytest.mark.parametrize(("strata", "extra"), [(None, 0.0), (7, 0.3)])
def test_sin_efecto_casi_nunca_ve_uno(strata, extra):
    seen = 0
    for seed in range(500):
        request = _request(28, strata, seed=seed)
        low, high = _analyze(request, _sales(request, seed=seed, extra=extra)).sales_change_ci
        seen += low > 0 or high < 0
    assert 0.03 <= seen / 500 <= 0.07


def test_con_las_unidades_pedidas_detecta_el_cambio():
    request = _request(20, detectable_change_pct=-0.1)
    request = _request(plan(PlanRequest(**request)).required_units, detectable_change_pct=-0.1)
    results = [
        _analyze({**request, "seed": s}, _sales({**request, "seed": s}, ratio=0.9, seed=s)) for s in range(300)
    ]
    assert np.mean([r.sales_change_ci[1] < 0 for r in results]) >= 0.75
    assert np.mean([r.sales_change_ci[0] <= -0.1 <= r.sales_change_ci[1] for r in results]) >= 0.92


@pytest.mark.parametrize(
    ("ratio", "test_price", "verdict"),
    [(0.95, 165, "conviene"), (0.5, 165, "no_conviene"), (0.77, 165, "no_concluyente"), (2.5, 130, "conviene")],
)
def test_el_veredicto_mira_la_ganancia_y_no_las_ventas(ratio, test_price, verdict):
    request = _request(60, test_price=test_price)
    result = _analyze(request, _sales(request, ratio=ratio))
    assert result.verdict.value == verdict
    margin = (test_price - 100) / 50
    assert 1 + result.profit_change_pct == pytest.approx((1 + result.sales_change_pct) * margin, abs=1e-3)
    assert result.elasticity == pytest.approx(
        math.log1p(result.sales_change_pct) / math.log(test_price / 150), abs=0.01
    )


def test_avisa_si_faltan_unidades_de_un_solo_precio():
    request = _request(40)
    prices = {a.unit_id: a.price for a in assign(PlanRequest(**request))}
    sales = _sales(request)
    lost = [s["unit_id"] for s in sales if prices[s["unit_id"]] == 165][:8]
    result = _analyze(request, [s for s in sales if s["unit_id"] not in lost])
    assert result.missing_units == lost and result.n_test == 12
    assert any("sesgado" in w for w in result.warnings)


# ---------------------------------------- API


def test_planificar_y_analizar_por_la_api(client, headers):
    first = client.post(f"{BASE}/plan", headers=headers, json=EJEMPLO_PLAN)
    assert first.status_code == 200
    assert client.post(f"{BASE}/plan", headers=headers, json=EJEMPLO_PLAN).json() == first.json()
    body = {"plan": EJEMPLO_PLAN, "sales": _sales(EJEMPLO_PLAN, ratio=0.95)}
    result = client.post(f"{BASE}/analyze", headers=headers, json=body).json()
    assert result["verdict"] == "conviene" and result["n_control"] == result["n_test"] == 28


@pytest.mark.parametrize("path", ["plan", "analyze"])
def test_piden_api_key(client, path):
    assert client.post(f"{BASE}/{path}", json={}).status_code in (401, 403)


@pytest.mark.parametrize(
    "changes",
    [
        {"test_price": 110},  # rompe el margen mínimo
        {"test_price": 150.5},  # casi igual al actual
        {"current_price": 90},
        {"units": [{"unit_id": "a"}] * 20},
        {"units": [{"unit_id": str(i), "stratum": str(i)} for i in range(20)]},
        {"baseline_sales": [0] * 20},
        {"detectable_change_pct": 0},
    ],
)
def test_un_plan_sin_sentido_da_422(client, headers, changes):
    resp = client.post(f"{BASE}/plan", headers=headers, json={**_request(), **changes})
    assert resp.status_code == 422


@pytest.mark.parametrize("case", ["desconocida", "repetida", "pocas", "sin_ventas"])
def test_resultados_que_no_se_pueden_analizar_dan_422(client, headers, case):
    request = _request()
    sales = _sales(request)
    sales = {
        "desconocida": [*sales, {"unit_id": "otra", "quantity_sold": 1}],
        "repetida": [*sales, sales[0]],
        "pocas": sales[:6],
        "sin_ventas": [{**s, "quantity_sold": 0} for s in sales],
    }[case]
    resp = client.post(f"{BASE}/analyze", headers=headers, json={"plan": request, "sales": sales})
    assert resp.status_code == 422


def test_valores_en_los_extremos_no_desbordan(client, headers):
    huge = _request(base_cost=0.0001, current_price=0.001, test_price=1e9, baseline_sales=[10**9] * 14)
    assert client.post(f"{BASE}/plan", headers=headers, json=huge).status_code == 200
    for in_test, in_control in [(0, 10**9), (1, 10**9), (10**9, 1)]:
        sales = [
            {"unit_id": a.unit_id, "quantity_sold": in_test if a.price == 1e9 else in_control}
            for a in assign(PlanRequest(**huge))
        ]
        resp = client.post(f"{BASE}/analyze", headers=headers, json={"plan": huge, "sales": sales})
        assert resp.status_code == (422 if in_test == 0 else 200)
