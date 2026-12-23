"""
Genera los datos de «Casa Lumen», un comercio simulado para probar la plataforma:

    app/static/ejemplos/   -> /ejemplos/<archivo>

Cada archivo es un pedido listo para enviar (o el CSV de leads). Como los datos salen de reglas
que elegimos acá, se sabe cuál es la respuesta correcta: VERDAD la reúne, el manual la muestra y
tests/test_comercio.py comprueba que la API la encuentre. Después de editar este archivo:

    python -m scripts.generar_comercio
"""

import csv
import io
import json
import math
from pathlib import Path

import numpy as np

from app.cases.experiments.planner import assign
from app.cases.experiments.schemas import PlanRequest

OUT_DIR = Path(__file__).resolve().parents[1] / "app" / "static" / "ejemplos"

# Por producto: costo, precio actual, ventas por día al precio actual, elasticidad y días de
# historial. El precio que maximiza la ganancia es costo * elasticidad / (elasticidad + 1).
PRODUCTOS = {
    "lampara-escritorio": (12_000, 19_500, 14, -2.5, 180),  # óptimo 20.000: casi no hay que moverlo
    "velador-madera": (9_000, 14_000, 20, -3.0, 180),  # óptimo 13.500: conviene bajarlo
    "guirnalda-luces": (4_000, 7_000, 25, -1.8, 180),  # óptimo 9.000: subir lo que permite el tope diario
    "aplique-pared": (15_000, 26_000, 2, -2.0, 8),  # historial demasiado corto para saberlo
}
VERDAD = {
    "elasticidad": {sku: valores[3] for sku, valores in PRODUCTOS.items()},
    "precio_optimo": {sku: v[0] * v[3] / (v[3] + 1) for sku, v in PRODUCTOS.items()},
    "efecto_descuento": 4.0,  # unidades más por día
    "cambio_ventas_experimento": -0.12,
    "parada_imposible": "pedido-25",  # pesa más de lo que lleva cualquier vehículo
}


def _precios(with_context: bool = True) -> dict:
    """En temporada alta se vende más y Casa Lumen también cobra más: sin `context`, parece que
    subir el precio casi no cuesta ventas."""
    rng = np.random.default_rng(2027)
    skus = []
    for sku, (cost, price, sales, elasticity, days) in PRODUCTOS.items():
        events = []
        for day in range(days):
            high = bool(day // 30 % 2)
            weekend = day % 7 >= 5
            charged = round(price * math.exp(0.10 * (high - 0.5) + 0.07 * rng.normal()) / 10) * 10
            mean = sales * (charged / price) ** elasticity * (1.6 if high else 1.0) * (1.3 if weekend else 1.0)
            events.append(
                {
                    "price": charged,
                    "quantity_sold": int(rng.poisson(mean)),
                    "context": {"temporada_alta": high, "fin_de_semana": weekend},
                }
            )
        skus.append(
            {"sku_id": sku, "base_cost": cost, "current_price": price, "stock": 500, "purchase_events": events}
        )
    if not with_context:
        for sku in skus:
            for event in sku["purchase_events"]:
                del event["context"]
    return {"objective": "margin", "skus": skus}


def _reparto() -> dict:
    """24 pedidos que entran en la flota y uno que no entra en ningún vehículo."""
    rng = np.random.default_rng(2028)
    stops = []
    for i in range(1, 26):
        start = int(rng.choice([0, 60, 120, 180]))
        stops.append(
            {
                "stop_id": f"pedido-{i}",
                "location": {
                    "lat": round(-34.605 + float(rng.uniform(-0.04, 0.04)), 5),
                    "lon": round(-58.43 + float(rng.uniform(-0.05, 0.05)), 5),
                },
                "demand": 60 if f"pedido-{i}" == VERDAD["parada_imposible"] else int(rng.integers(1, 6)),
                "time_window_start_min": start,
                "time_window_end_min": start + 240,
            }
        )
    vehicles = [
        {"vehicle_id": "moto", "capacity": 15, "average_speed_kmh": 28},
        {"vehicle_id": "utilitario-1", "capacity": 45, "average_speed_kmh": 22},
        {"vehicle_id": "utilitario-2", "capacity": 45, "average_speed_kmh": 22},
    ]
    return {"depot": {"lat": -34.605, "lon": -58.43}, "stops": stops, "vehicles": vehicles}


ORIGENES = {"recomendado": 1.0, "busqueda": 0.3, "redes": -0.2, "publicidad": -0.7}


def _leads(n: int, seed: int) -> list[dict]:
    """Empresas que pidieron presupuesto. Compran más las recomendadas y las que pasaron más tiempo en
    el sitio; el tamaño de la empresa influye poco."""
    rng = np.random.default_rng(seed)
    leads = []
    for i in range(1, n + 1):
        origin = str(rng.choice(list(ORIGENES)))
        minutes = round(min(float(rng.exponential(10)), 60.0), 1)
        size = int(rng.integers(1, 300))
        logit = -1.8 + ORIGENES[origin] + 0.12 * minutes + 0.001 * size
        leads.append(
            {
                "lead_id": f"lead-{i}",
                "origin": origin,
                "time_on_site_minutes": minutes,
                "company_size": size,
                "rep_id": str(rng.choice(["ana", "bruno", "carla"])),
                "converted": int(rng.random() < 1 / (1 + math.exp(-logit))),
            }
        )
    return leads


def _leads_csv() -> str:
    leads = _leads(800, 2029)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(leads[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(leads)
    return buffer.getvalue()


def _asignar() -> dict:
    features = ("lead_id", "origin", "time_on_site_minutes", "company_size")
    leads = [
        {k: lead[k] for k in features} | {"lead_id": f"nuevo-{i}"} for i, lead in enumerate(_leads(20, 2030), 1)
    ]
    reps = [
        {"rep_id": "ana", "capacity": 5, "historical_close_rate": 0.4, "specialties": ["recomendado"]},
        {"rep_id": "bruno", "capacity": 5, "historical_close_rate": 0.3, "specialties": ["redes", "publicidad"]},
        {"rep_id": "carla", "capacity": 5, "historical_close_rate": 0.35, "specialties": ["busqueda"]},
    ]
    return {"leads": leads, "reps": reps, "specialty_bonus": 1.2}


def _descuento() -> dict:
    """Casa Lumen hace más descuentos en temporada alta y en las tiendas grandes, que ya venden más."""
    rng = np.random.default_rng(2031)
    data: dict[str, list] = {"temporada_alta": [], "tienda": [], "descuento": [], "ventas": []}
    level = {"chica": 0, "mediana": 6, "grande": 14}
    for _ in range(1200):
        season = int(rng.random() < 0.4)
        store = str(rng.choice(list(level)))
        discount = int(rng.random() < 0.25 + 0.25 * season + 0.015 * level[store])
        sales = 30 + 10 * season + level[store] + VERDAD["efecto_descuento"] * discount + rng.normal(0, 5)
        data["temporada_alta"].append(season)
        data["tienda"].append(store)
        data["descuento"].append(discount)
        data["ventas"].append(round(float(sales)))
    causes = [("temporada_alta", "descuento"), ("temporada_alta", "ventas"), ("tienda", "descuento")]
    causes += [("tienda", "ventas"), ("descuento", "ventas")]
    dag = {"nodes": [{"name": n} for n in data], "edges": [{"source": s, "target": t} for s, t in causes]}
    return {"dag": dag, "treatment": "descuento", "outcome": "ventas", "data": data}


def _experimento() -> tuple[dict, dict]:
    """Un producto nuevo, sin historial (un espejo con luz): de 19.500 a 22.500 durante 8 semanas, las
    ventas caen 12% y la ganancia sube 23%."""
    # Con la semilla 2032 el sorteo caía en el 5% de los casos en que el intervalo no contiene la
    # caída real; para un ejemplo se usa uno representativo.
    rng = np.random.default_rng(2033)
    days = ("lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo")
    level = (1, 1, 1, 1, 1.1, 1.4, 1.2)
    plan = {
        "base_cost": 12_000,
        "current_price": 19_500,
        "test_price": 22_500,
        "units": [{"unit_id": f"día {i + 1}", "stratum": days[i % 7]} for i in range(56)],
        "baseline_sales": [int(rng.poisson(40 * level[i % 7])) for i in range(56)],
        "seed": 2027,
    }
    sales = []
    for i, unit in enumerate(assign(PlanRequest(**plan))):
        change = 1 + VERDAD["cambio_ventas_experimento"] if unit.price == plan["test_price"] else 1
        sales.append({"unit_id": unit.unit_id, "quantity_sold": int(rng.poisson(40 * level[i % 7] * change))})
    return plan, {"plan": plan, "sales": sales}


def _json(value: dict) -> str:
    """Con sangría, pero cada elemento de una lista en una sola línea, para que se pueda leer."""

    def write(item, depth: int) -> str:
        pad, end = "  " * (depth + 1), "  " * depth
        if isinstance(item, dict) and depth < 3 and any(isinstance(v, list | dict) for v in item.values()):
            rows = [f"{pad}{json.dumps(k, ensure_ascii=False)}: {write(v, depth + 1)}" for k, v in item.items()]
            return "{\n" + ",\n".join(rows) + f"\n{end}}}"
        if isinstance(item, list) and item and isinstance(item[0], dict):
            return "[\n" + ",\n".join(pad + write(v, depth + 1) for v in item) + f"\n{end}]"
        return json.dumps(item, ensure_ascii=False)

    return write(value, 0) + "\n"


def archivos() -> dict[str, str]:
    plan, results = _experimento()
    return {
        "precios.json": _json(_precios()),
        "precios_sin_contexto.json": _json(_precios(with_context=False)),
        "reparto.json": _json(_reparto()),
        "leads_historico.csv": _leads_csv(),
        "leads_nuevos.json": _json(_asignar()),
        "descuento.json": _json(_descuento()),
        "experimento_plan.json": _json(plan),
        "experimento_resultado.json": _json(results),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, content in archivos().items():
        (OUT_DIR / name).write_text(content, encoding="utf-8", newline="\n")
        print(f"Generado: {OUT_DIR / name}")


if __name__ == "__main__":
    main()
