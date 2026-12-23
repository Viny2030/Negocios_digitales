"""Pruebas de propiedades (Hypothesis): para CUALQUIER pedido que pase la validación de los
esquemas, el motor responde sin excepciones y cumple las reglas de negocio.

Los tests de ejemplo fijos no encontraron el desborde de DynamicPricing con pendiente casi
nula ni el 500 de LeadMatch con Infinity (auditoría del 11/12/2026): los dos aparecen en
entradas que nadie escribe a mano. Acá las entradas salen de todo el rango que los
esquemas aceptan, así que un pedido válido que rompa el motor aparece en CI.

Los generadores producen diccionarios "parecidos" a un pedido y se validan con el propio
esquema: lo que el esquema rechaza se descarta (`reject`), y así el rango probado es
exactamente el que la API acepta, sin duplicar sus reglas acá.
"""

import math
import os

import numpy as np
import pandas as pd
from hypothesis import HealthCheck, given, reject, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from app.cases.dynamic_pricing.schemas import PRECIO_MAXIMO, PRECIO_MINIMO, UNIDADES_MAXIMAS, PricingRequest
from app.cases.dynamic_pricing.service import price_skus
from app.cases.lead_match.matching import match_leads
from app.cases.lead_match.schemas import MAX_COMPANY_SIZE, MAX_TIME_ON_SITE_MINUTES, MatchRequest
from app.cases.lead_match.scoring import ConversionScorer
from app.cases.lead_match.train import _build_pipeline
from app.cases.smart_route.schemas import RoutingRequest
from app.cases.smart_route.solver import solve

# 150 casos por propiedad en cada corrida de CI. Para una búsqueda más profunda:
#   PROPIEDADES_EJEMPLOS=3000 python -m pytest tests/test_propiedades.py
AJUSTES = settings(
    max_examples=int(os.environ.get("PROPIEDADES_EJEMPLOS", "150")),
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

# Floats positivos de todo el rango representable (incluye 5e-324 y 1.7e308): el esquema
# solo pide > 0 o >= 0, así que la API los acepta y el motor tiene que soportarlos.
positivos = st.floats(min_value=0, exclude_min=True, allow_nan=False, allow_infinity=False)
no_negativos = st.floats(min_value=0, allow_nan=False, allow_infinity=False)
enteros_no_negativos = st.integers(min_value=0, max_value=UNIDADES_MAXIMAS)
ids = st.text(alphabet="abcdefghij0123456789", min_size=1, max_size=6)


def _validar(modelo, datos):
    try:
        return modelo.model_validate(datos)
    except ValidationError:
        reject()


def _todos_finitos(valores) -> bool:
    return all(v is None or math.isfinite(v) for v in valores)


# ---------------------------------------- DynamicPricing

# Todo el rango de precios que acepta el esquema, extremos incluidos.
precios = st.floats(min_value=PRECIO_MINIMO, max_value=PRECIO_MAXIMO)

contexto = st.fixed_dictionaries(
    {"temporada": st.sampled_from(["alta", "baja"]), "indice": st.floats(min_value=-1e12, max_value=1e12)}
)

sku = st.fixed_dictionaries(
    {
        "base_cost": precios,
        "current_price": precios,
        "stock": enteros_no_negativos,
        "purchase_events": st.lists(
            st.fixed_dictionaries({"price": precios, "quantity_sold": enteros_no_negativos, "context": contexto}),
            max_size=30,
        ),
        "min_margin_pct": st.floats(min_value=0, max_value=0.99),
        "max_daily_variation_pct": st.floats(min_value=0.001, max_value=1),
        "max_competitor_premium_pct": st.floats(min_value=0, max_value=5),
    },
    optional={"competitor_price": precios, "current_context": contexto},
)


@AJUSTES
@given(skus=st.lists(sku, min_size=1, max_size=3), objective=st.sampled_from(["margin", "volume"]))
def test_pricing_responde_y_respeta_el_margen_minimo(skus, objective):
    request = _validar(
        PricingRequest, {"objective": objective, "skus": [{**s, "sku_id": f"s{i}"} for i, s in enumerate(skus)]}
    )
    response = price_skus(request)

    for pedido, resultado in zip(request.skus, response.results, strict=True):
        numeros = [
            resultado.recommended_price,
            resultado.expected_quantity,
            resultado.expected_margin_pct,
            resultado.expected_margin_on_cost_pct,
            resultado.expected_profit,
            resultado.elasticity,
        ]
        assert _todos_finitos(numeros), resultado
        piso = pedido.base_cost * (1 + pedido.min_margin_pct)
        assert resultado.recommended_price >= piso * (1 - 1e-6), (piso, resultado)
        if resultado.expected_quantity is not None:
            assert 0 <= resultado.expected_quantity <= pedido.stock * (1 + 1e-9) + 1e-9


# ---------------------------------------- SmartRoute

ubicacion = st.fixed_dictionaries(
    {"lat": st.floats(min_value=-90, max_value=90), "lon": st.floats(min_value=-180, max_value=180)}
)


@st.composite
def parada(draw):
    # La ventana se arma como inicio + duración > 0: generar los dos extremos por separado
    # producía la mitad de las paradas con la ventana al revés, que el esquema rechaza.
    inicio = draw(st.integers(min_value=0, max_value=10**6))
    return {
        "location": draw(ubicacion),
        "demand": draw(no_negativos),
        "time_window_start_min": inicio,
        "time_window_end_min": inicio + draw(st.integers(min_value=1, max_value=10**6)),
        "service_time_min": draw(no_negativos),
    }


vehiculo = st.fixed_dictionaries(
    {"capacity": positivos, "average_speed_kmh": positivos, "max_route_duration_min": positivos}
)


@AJUSTES
@given(
    deposito=ubicacion,
    paradas=st.lists(parada(), min_size=1, max_size=10),
    vehiculos=st.lists(vehiculo, min_size=1, max_size=4),
)
def test_smart_route_cubre_cada_parada_una_vez_y_respeta_las_reglas(deposito, paradas, vehiculos):
    request = _validar(
        RoutingRequest,
        {
            "depot": deposito,
            "stops": [{**p, "stop_id": f"p{i}"} for i, p in enumerate(paradas)],
            "vehicles": [{**v, "vehicle_id": f"v{i}"} for i, v in enumerate(vehiculos)],
        },
    )
    response = solve(request)

    asignadas = [s.stop_id for r in response.routes for s in r.stops]
    assert sorted(asignadas + response.unassigned_stops) == sorted(s.stop_id for s in request.stops)

    paradas_por_id = {s.stop_id: s for s in request.stops}
    vehiculos_por_id = {v.vehicle_id: v for v in request.vehicles}
    assert len({r.vehicle_id for r in response.routes}) == len(response.routes)
    for ruta in response.routes:
        vehiculo_ruta = vehiculos_por_id[ruta.vehicle_id]
        assert _todos_finitos([ruta.total_distance_km, ruta.total_duration_min, ruta.load_used])
        assert ruta.load_used <= vehiculo_ruta.capacity
        assert ruta.total_duration_min <= vehiculo_ruta.max_route_duration_min + 0.01
        for s in ruta.stops:
            assert _todos_finitos([s.arrival_min, s.departure_min])
            assert s.arrival_min <= paradas_por_id[s.stop_id].time_window_end_min + 0.01


# ---------------------------------------- LeadMatch


def _modelo_entrenado():
    rng = np.random.default_rng(0)
    n = 300
    tiempo = rng.uniform(0, 40, n)
    X = pd.DataFrame(
        {
            "origin": rng.choice(["ads", "organic", "referral"], n),
            "time_on_site_minutes": tiempo,
            "company_size": rng.integers(1, 900, n),
        }
    )
    return _build_pipeline().fit(X, (tiempo > 20).astype(int))


SCORERS = {
    "heuristica": ConversionScorer(model=None, is_default=True),
    "modelo": ConversionScorer(model=_modelo_entrenado(), is_default=False),
}

lead = st.fixed_dictionaries(
    {
        "origin": st.sampled_from(["ads", "organic", "referral", "otro_canal"]),
        "time_on_site_minutes": st.floats(min_value=0, max_value=MAX_TIME_ON_SITE_MINUTES),
        "company_size": st.integers(min_value=0, max_value=MAX_COMPANY_SIZE),
    }
)
vendedor = st.fixed_dictionaries(
    {
        "capacity": st.integers(min_value=0, max_value=5),
        "historical_close_rate": st.floats(min_value=0, max_value=1),
        "specialties": st.lists(st.sampled_from(["ads", "organic", "referral"]), max_size=2),
    }
)


@AJUSTES
@given(
    leads=st.lists(lead, min_size=1, max_size=12),
    vendedores=st.lists(vendedor, min_size=1, max_size=5),
    bonus=st.floats(min_value=1, max_value=1e6),
    scorer=st.sampled_from(sorted(SCORERS)),
)
def test_lead_match_asigna_cada_lead_a_lo_sumo_una_vez_y_respeta_cupos(leads, vendedores, bonus, scorer):
    request = _validar(
        MatchRequest,
        {
            "leads": [{**ld, "lead_id": f"l{i}"} for i, ld in enumerate(leads)],
            "reps": [{**r, "rep_id": f"r{i}"} for i, r in enumerate(vendedores)],
            "specialty_bonus": bonus,
        },
    )
    probabilidades = SCORERS[scorer].predict_many(request.leads)
    assert all(0 <= p <= 1 for p in probabilidades.values())

    asignaciones, sin_asignar = match_leads(request.leads, probabilidades, request.reps, request.specialty_bonus)

    asignados = [a.lead_id for a in asignaciones]
    assert len(asignados) == len(set(asignados))
    assert sorted(asignados + sin_asignar) == sorted(ld.lead_id for ld in request.leads)
    cupo_total = sum(min(r.capacity, len(request.leads)) for r in request.reps)
    assert len(asignaciones) == min(len(request.leads), cupo_total)
    cupos = {r.rep_id: r.capacity for r in request.reps}
    for rep_id in {a.rep_id for a in asignaciones}:
        assert sum(a.rep_id == rep_id for a in asignaciones) <= cupos[rep_id]
    assert _todos_finitos([a.match_score for a in asignaciones] + [a.conversion_probability for a in asignaciones])
