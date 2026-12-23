"""Estimación de efectos (/causal/effects): recupera efectos conocidos, y se niega a responder o
avisa cuando el resultado no sería confiable."""

import json
import math

import numpy as np
import pytest

from app.cases.causal import estimation as est
from app.cases.causal.effects import EffectNotEstimableError, estimate_effect
from app.cases.causal.schemas import MAX_ROWS, EffectRequest

URL = "/api/v1/causal/effects"
CONFOUNDED = {
    "nodes": [{"name": "z"}, {"name": "t"}, {"name": "y"}],
    "edges": [{"source": "z", "target": "t"}, {"source": "z", "target": "y"}, {"source": "t", "target": "y"}],
}


def _sigmoid(v):
    return 1 / (1 + np.exp(-v))


def _data(n=1000, effect=2.0, strength=1.0, seed=1, confusion=lambda z: z) -> dict[str, list]:
    """`z` mueve a la vez el tratamiento y el resultado; el efecto real es `effect`."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    t = rng.binomial(1, _sigmoid(strength * confusion(z)))
    y = effect * t + 3 * confusion(z) + rng.normal(size=n)
    return {"z": z.tolist(), "t": t.tolist(), "y": y.tolist()}


def _payload(data=None, dag=CONFOUNDED, **changes) -> dict:
    return {"dag": dag, "treatment": "t", "outcome": "y", "data": data or _data(), **changes}


def _estimate(data=None, **changes):
    return estimate_effect(EffectRequest.model_validate(_payload(data, **changes)))


@pytest.fixture()
def headers(company_api_key):
    return {"X-API-Key": company_api_key}


# ---------------------------------------- CAU-03: estimación


def test_recupera_el_efecto_que_la_comparacion_simple_exagera():
    result = _estimate()
    assert result.unadjusted_difference > 4
    assert result.ci_95[0] < 2.0 < result.ci_95[1]
    assert result.ate == pytest.approx(2.0, abs=0.25)
    assert result.adjustment_set == ["z"]
    assert (result.n, result.n_treated + result.n_control, result.outcome_type) == (1000, 1000, "numerico")
    assert result.warnings == []


@pytest.mark.parametrize(
    "confusion",
    [lambda z: z, lambda z: z**2 - 1, lambda z: abs(z) - 0.8],
    ids=["recta", "cuadrado", "valor_absoluto"],
)
def test_poco_sesgo_y_cobertura_correcta(confusion):
    """Con una confusión curva y modelos solo lineales, la cobertura del intervalo era 0%."""
    covered, errors = 0, []
    for seed in range(60):
        data = _data(n=600, seed=seed, confusion=confusion)
        z, t, y = (np.array(data[c], dtype=float) for c in "zty")
        x, _linear = est.expand(z[:, None], t)
        result = est.estimate_ate(x, t, y, False, seed)
        errors.append(result.ate - 2.0)
        covered += result.ci_95[0] <= 2.0 <= result.ci_95[1]
    assert abs(np.mean(errors)) < 0.1
    assert covered / 60 >= 0.85


def test_resultado_binario_en_puntos_de_probabilidad():
    rng = np.random.default_rng(3)
    z = rng.normal(size=4000)
    t = rng.binomial(1, _sigmoid(z))
    y = rng.binomial(1, 0.2 + 0.15 * t + 0.3 * (z > 0))
    result = _estimate({"z": z.tolist(), "t": t.astype(bool).tolist(), "y": y.tolist()})
    assert result.outcome_type == "binario"
    assert result.ci_95[0] < 0.15 < result.ci_95[1]
    assert result.unadjusted_difference > 0.2


def test_ajusta_por_categorias_de_texto():
    rng = np.random.default_rng(4)
    zone = rng.integers(0, 3, size=1500)
    t = rng.binomial(1, np.array([0.3, 0.5, 0.7])[zone])
    y = 1.0 * t + np.array([0.0, 5.0, 10.0])[zone] + rng.normal(size=1500)
    names = np.array(["norte", "centro", "sur"])[zone]
    result = _estimate({"z": names.tolist(), "t": t.tolist(), "y": y.tolist()})
    assert result.ate == pytest.approx(1.0, abs=0.2)
    assert {b.variable for b in result.diagnostics.balance} == {"z=norte", "z=centro", "z=sur"}


def test_sin_confusion_equivale_a_la_diferencia_simple():
    dag = {"nodes": [{"name": "t"}, {"name": "y"}], "edges": [{"source": "t", "target": "y"}]}
    result = _estimate(_data(strength=0), dag=dag)
    assert result.adjustment_set == []
    assert result.diagnostics.balance == []
    assert result.ate == pytest.approx(result.unadjusted_difference, abs=0.05)


def test_la_misma_semilla_da_el_mismo_resultado():
    assert _estimate(seed=5) == _estimate(seed=5)


def test_usa_el_ajuste_pedido_si_es_valido():
    assert _estimate(adjustment_set=["z"]).adjustment_set == ["z"]


def test_descarta_filas_incompletas_y_avisa_si_son_muchas():
    data = _data()
    data["z"][:100] = [None] * 100
    result = _estimate(data)
    assert (result.n, result.rows_dropped) == (900, 100)
    assert any("datos vacíos" in w for w in result.warnings)


# ---------------------------------------- CAU-04: diagnósticos


def test_sin_solapamiento_no_devuelve_un_numero():
    with pytest.raises(EffectNotEstimableError, match="solapamiento"):
        _estimate(_data(strength=6))


def test_tratamiento_determinado_por_la_covariable_no_es_estimable():
    data = _data()
    data["t"] = [int(z > 0) for z in data["z"]]
    with pytest.raises(EffectNotEstimableError, match="solapamiento"):
        _estimate(data)


def test_el_balance_mejora_al_ajustar():
    balance = {b.variable: b for b in _estimate().diagnostics.balance}
    assert set(balance) == {"z", "z (dispersión)"}
    assert abs(balance["z"].smd_before) > 0.5
    assert all(abs(b.smd_after) < est.MAX_SMD_AFTER for b in balance.values())


def test_el_balance_detecta_grupos_con_igual_promedio_y_distinta_dispersion():
    data = _data(confusion=lambda z: z**2 - 1)
    before = {b.variable: b.smd_before for b in _estimate(data).diagnostics.balance}
    assert abs(before["z"]) < 0.2 < abs(before["z (dispersión)"])


def test_el_placebo_da_cero():
    placebo = _estimate().diagnostics.placebo
    assert placebo.passed is True
    assert abs(placebo.estimate) < 0.5


def test_control_negativo_detecta_una_causa_omitida():
    """`u` no está en el grafo. Afecta al tratamiento, al resultado y a las ventas previas."""
    rng = np.random.default_rng(8)
    z, u = rng.normal(size=(2, 2000))
    t = rng.binomial(1, _sigmoid(z + u))
    data = {
        "z": z.tolist(),
        "t": t.tolist(),
        "y": (2 * t + z + 2 * u + rng.normal(size=2000)).tolist(),
        "previo": (z + 2 * u + rng.normal(size=2000)).tolist(),
    }
    result = _estimate(data, negative_control_outcome="previo")
    assert result.ate > 2.5  # sesgado, y sin el control negativo no habría ninguna señal
    assert result.diagnostics.negative_control.passed is False
    assert any("control negativo" in w for w in result.warnings)


def test_control_negativo_sin_causa_omitida():
    data = _data()
    rng = np.random.default_rng(9)
    data["previo"] = (np.array(data["z"]) + rng.normal(size=1000)).tolist()
    assert _estimate(data, negative_control_outcome="previo").diagnostics.negative_control.passed is True


def test_e_value_con_la_formula_publicada():
    # VanderWeele y Ding (2017): un riesgo relativo de 3,9 tiene un E-value de 7,26.
    assert est._e_value(3.9) == pytest.approx(7.26, abs=0.01)
    assert est._e_value(1 / 3.9) == pytest.approx(7.26, abs=0.01)
    assert est._e_value(1.0) == 1.0


def test_e_value_es_uno_si_el_intervalo_incluye_el_cero():
    result = _estimate(_data(effect=0.0))
    assert result.ci_95[0] < 0 < result.ci_95[1]
    assert result.diagnostics.e_value.ci_limit == 1.0


def test_pocas_observaciones_para_curvas_avisa():
    result = _estimate(_data(n=130, strength=0.3), adjustment_set=["z"])
    assert result.n_treated >= 50 and not any("lineales" in w for w in result.warnings)

    rng = np.random.default_rng(2)
    extra = {f"w{i}": rng.normal(size=130).tolist() for i in range(3)}
    dag = {"nodes": [*CONFOUNDED["nodes"], *({"name": n} for n in extra)], "edges": CONFOUNDED["edges"]}
    result = _estimate({**_data(n=130, strength=0.3), **extra}, dag=dag, adjustment_set=["z", *extra])
    assert any("lineales" in w for w in result.warnings)


# ---------------------------------------- Pedidos que no se pueden responder


def _with(column, values):
    data = _data(n=200)
    data[column] = values(data[column])
    return data


@pytest.mark.parametrize(
    ("changes", "text"),
    [
        (
            {"dag": {**CONFOUNDED, "nodes": [{"name": "z", "observed": False}, {"name": "t"}, {"name": "y"}]}},
            "t <- z -> y",
        ),
        ({"adjustment_set": []}, "no es válido según el grafo"),
        ({"data": {"t": [0, 1], "y": [1, 2]}}, "Faltan columnas"),
        ({"data": _with("z", lambda v: v[:-1])}, "mismo largo"),
        ({"data": _with("t", lambda v: [2] * len(v))}, "solo 0 o 1"),
        ({"data": _with("t", lambda v: ["si"] * len(v))}, "solo 0 o 1"),
        ({"data": _with("y", lambda v: ["x"] * len(v))}, "numérica"),
        ({"data": _with("y", lambda v: [7] * len(v))}, "no varía"),
        ({"data": _with("y", lambda v: [1e300] * len(v))}, "mayores a"),
        ({"data": _with("y", lambda v: [10**400] * len(v))}, "mayores a"),
        ({"data": _with("z", lambda v: ["a", *v[1:]])}, "mezcla números y textos"),
        ({"data": _with("z", lambda v: [f"c{i}" for i in range(len(v))])}, "200 categorías"),
        ({"data": _with("z", lambda v: [f"c{i % 20}" for i in range(len(v))])}, "la muestra admite"),
        ({"data": _with("z", lambda v: [None] * len(v))}, "al menos 50"),
        ({"data": _with("t", lambda v: [1] * 10 + [0] * (len(v) - 10))}, "al menos 50"),
        ({"data": _with("y", lambda v: [1] + [0] * (len(v) - 1))}, "de cada tipo"),
        ({"negative_control_outcome": "z"}, "ya se usa"),
        ({"negative_control_outcome": "otra"}, "Faltan columnas"),
        ({"treatment": "nada"}, "no está en el grafo"),
    ],
)
def test_da_422_con_una_explicacion(client, headers, changes, text):
    resp = client.post(URL, headers=headers, json=_payload(**{"data": _data(n=200), **changes}))
    assert resp.status_code == 422
    assert text in resp.json()["detail"], resp.json()


def test_control_negativo_que_el_tratamiento_si_afecta():
    dag = {
        "nodes": [*CONFOUNDED["nodes"], {"name": "m"}],
        "edges": [*CONFOUNDED["edges"], {"source": "t", "target": "m"}],
    }
    with pytest.raises(EffectNotEstimableError, match="influye sobre 'm'"):
        _estimate(_data(), dag=dag, negative_control_outcome="m")


def test_demasiadas_filas():
    n = MAX_ROWS + 1
    with pytest.raises(EffectNotEstimableError, match="hasta 50000"):
        _estimate({"z": [0] * n, "t": [0] * n, "y": [0] * n})


@pytest.mark.parametrize("value", ["NaN", "Infinity"])
def test_numeros_no_finitos_dan_422(client, headers, value):
    body = json.dumps(_payload(_data(n=200)))
    first = json.dumps(_data(n=200)["y"][0])
    resp = client.post(
        URL, headers={**headers, "Content-Type": "application/json"}, content=body.replace(first, value, 1)
    )
    assert resp.status_code == 422


def test_requiere_api_key(client):
    assert client.post(URL, json=_payload()).status_code == 401


def test_el_ejemplo_de_docs_da_lo_que_dice_el_manual(client, headers):
    example = client.get("/openapi.json").json()["components"]["schemas"]["EffectRequest"]["examples"][0]
    body = client.post(URL, headers=headers, json=example).json()
    assert body["unadjusted_difference"] == pytest.approx(8.9, abs=0.05)
    assert body["ate"] == pytest.approx(5, abs=0.2)
    assert body["warnings"] == []


@pytest.mark.parametrize("seed", range(40))
def test_datos_al_azar_responden_o_explican_por_que_no(seed):
    """Escalas extremas, columnas constantes, vacíos y grupos desparejos: nunca otra excepción,
    y si hay respuesta, con todos los números finitos."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 400))
    scale = 10.0 ** rng.integers(-12, 13)
    z = rng.choice([0.0, 1.0, 5.0], size=n) if seed % 3 else np.clip(rng.normal(size=n) * scale, -1e12, 1e12)
    y = rng.integers(0, 2, size=n) if seed % 2 else np.clip(rng.normal(size=n) * scale, -1e12, 1e12)
    data = {"z": z.tolist(), "t": rng.binomial(1, rng.uniform(0.05, 0.95), size=n).tolist(), "y": y.tolist()}
    if seed % 5 == 0:
        data["z"][0] = None
    try:
        result = _estimate(data)
    except EffectNotEstimableError:
        return
    assert all(map(math.isfinite, (result.ate, result.std_error, *result.ci_95)))
    json.dumps(result.model_dump(), allow_nan=False)
