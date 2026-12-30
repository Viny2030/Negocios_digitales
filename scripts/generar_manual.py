"""
Genera los manuales de la plataforma en español e inglés, con sus dos grafos:

    app/static/manual.html      -> /manual
    app/static/manual_en.html   -> /manual/en

Los dos idiomas comparten la posición de los nodos y las conexiones, así un grafo no
puede cambiar en un idioma y quedar viejo en el otro. Después de editar este archivo:

    python -m scripts.generar_manual

tests/test_manual.py falla si los HTML no coinciden con lo que genera este script.
"""

from html import escape
from pathlib import Path

STATIC_DIR = Path(__file__).resolve().parents[1] / "app" / "static"

# ---------------------------------------------------------------------------------------
# Grafos: posición y tipo de cada nodo (id, x, y, ancho, alto, tipo) y conexiones.
# ---------------------------------------------------------------------------------------
_COL = (50, 290, 530, 770)
_ROW = {
    "pricing": 140,
    "route": 240,
    "upload": 340,
    "train": 440,
    "match": 540,
    "graphs": 640,
    "effects": 740,
    "experiments": 840,
}
_W, _H = 200, 58

FLOW_NODES = [
    ("client", 30, 30, 170, _H, "input"),
    ("ip", 230, 30, 170, _H, "control"),
    ("size", 430, 30, 170, _H, "control"),
    ("company_limit", 630, 30, 170, _H, "control"),
    ("auth", 830, 30, 170, _H, "control"),
    ("pricing_ep", _COL[0], _ROW["pricing"], _W, _H, "endpoint"),
    ("elasticity", _COL[1], _ROW["pricing"], _W, _H, "process"),
    ("optimizer", _COL[2], _ROW["pricing"], _W, _H, "process"),
    ("price", _COL[3], _ROW["pricing"], _W, _H, "output"),
    ("route_ep", _COL[0], _ROW["route"], _W, _H, "endpoint"),
    ("savings", _COL[1], _ROW["route"], _W, _H, "process"),
    ("feasible", _COL[2], _ROW["route"], _W, _H, "process"),
    ("routes", _COL[3], _ROW["route"], _W, _H, "output"),
    ("upload_ep", _COL[0], _ROW["upload"], _W, _H, "endpoint"),
    ("ingest", _COL[1], _ROW["upload"], _W, _H, "process"),
    ("csv", _COL[2], _ROW["upload"], _W, _H, "store"),
    ("train_ep", _COL[0], _ROW["train"], _W, _H, "endpoint"),
    ("training", _COL[1], _ROW["train"], _W, _H, "process"),
    ("registry", _COL[2], _ROW["train"], _W, _H, "store"),
    ("match_ep", _COL[0], _ROW["match"], _W, _H, "endpoint"),
    ("scoring", _COL[1], _ROW["match"], _W, _H, "process"),
    ("hungarian", _COL[2], _ROW["match"], _W, _H, "process"),
    ("assignments", _COL[3], _ROW["match"], _W, _H, "output"),
    ("graphs_ep", _COL[0], _ROW["graphs"], _W, _H, "endpoint"),
    ("graph_check", _COL[1], _ROW["graphs"], _W, _H, "process"),
    ("graph_store", _COL[2], _ROW["graphs"], _W, _H, "store"),
    ("run_store", _COL[3], _ROW["graphs"], _W, _H, "store"),
    ("effects_ep", _COL[0], _ROW["effects"], _W, _H, "endpoint"),
    ("adjustment", _COL[1], _ROW["effects"], _W, _H, "process"),
    ("estimation", _COL[2], _ROW["effects"], _W, _H, "process"),
    ("effect", _COL[3], _ROW["effects"], _W, _H, "output"),
    ("experiments_ep", _COL[0], _ROW["experiments"], _W, _H, "endpoint"),
    ("sample_size", _COL[1], _ROW["experiments"], _W, _H, "process"),
    ("comparison", _COL[2], _ROW["experiments"], _W, _H, "process"),
    ("verdict", _COL[3], _ROW["experiments"], _W, _H, "output"),
]


def _lane_edges(row: int, count: int) -> list[str]:
    y = row + _H // 2
    return [f"M{_COL[i] + _W} {y} L{_COL[i + 1]} {y}" for i in range(count - 1)]


FLOW_EDGES = [
    f"M200 {30 + _H // 2} L230 {30 + _H // 2}",
    f"M400 {30 + _H // 2} L430 {30 + _H // 2}",
    f"M600 {30 + _H // 2} L630 {30 + _H // 2}",
    f"M800 {30 + _H // 2} L830 {30 + _H // 2}",
    # De la autenticación a cada producto, por una línea común a la izquierda.
    *[f"M915 88 L915 114 L22 114 L22 {y + _H // 2} L{_COL[0]} {y + _H // 2}" for y in _ROW.values()],
    *_lane_edges(_ROW["pricing"], 4),
    *_lane_edges(_ROW["route"], 4),
    *_lane_edges(_ROW["upload"], 3),
    *_lane_edges(_ROW["train"], 3),
    *_lane_edges(_ROW["match"], 4),
    *_lane_edges(_ROW["graphs"], 3),
    *_lane_edges(_ROW["effects"], 4),
    *_lane_edges(_ROW["experiments"], 4),
    # El entrenamiento lee el CSV y el scoring usa el modelo vigente.
    f"M{_COL[2] + 40} {_ROW['upload'] + _H} L{_COL[1] + _W - 40} {_ROW['train']}",
    f"M{_COL[2] + 40} {_ROW['train'] + _H} L{_COL[1] + _W - 40} {_ROW['match']}",
    # La estimación puede partir de un grafo guardado, y guardar su resultado.
    f"M{_COL[2] + 40} {_ROW['graphs'] + _H} L{_COL[1] + _W - 40} {_ROW['effects']}",
    f"M{_COL[2] + _W - 40} {_ROW['effects']} L{_COL[3] + 40} {_ROW['graphs'] + _H}",
]
FLOW_LABELS = [("reads", 575, 428), ("current", 615, 528), ("uses_graph", 602, 728), ("if_save", 850, 728)]
FLOW_VIEWBOX = (1020, 920)

INFO_NODES = [
    ("company", 30, 30, 270, 104, "store"),
    ("dataset", 385, 30, 270, 104, "store"),
    ("csv", 740, 30, 270, 104, "store"),
    ("current", 30, 205, 270, 72, "store"),
    ("model", 385, 190, 270, 104, "store"),
    ("invitation", 30, 296, 270, 72, "store"),
    ("train_cols", 740, 190, 270, 72, "process"),
    ("unused_cols", 740, 290, 270, 72, "muted"),
    ("graph", 30, 385, 270, 88, "store"),
    ("run", 385, 385, 270, 104, "store"),
    ("pricing_in", 30, 575, 186, 72, "input"),
    ("route_in", 231, 575, 186, 72, "input"),
    ("match_in", 432, 575, 186, 72, "input"),
    ("experiments_in", 633, 575, 186, 72, "input"),
    ("effects_in", 834, 575, 186, 72, "input"),
]
INFO_EDGES = [
    "M300 82 L385 82",
    "M655 82 L740 82",
    "M875 134 L875 190",
    "M1010 82 L1032 82 L1032 326 L1010 326",
    "M740 226 L655 226",
    "M260 134 L260 170 L342 170 L342 215 L385 215",
    "M300 250 L385 250",
    # La empresa guarda grafos y estimaciones; una estimación puede usar un grafo guardado.
    "M30 82 L14 82 L14 429 L30 429",
    # Cada invitación la usa una sola empresa, al registrarse.
    "M14 332 L30 332",
    "M14 429 L14 505 L520 505 L520 489",
    "M300 429 L385 429",
    "M927 575 L927 437 L655 437",
]
INFO_LABELS = [
    ("one_to_many", 342, 72),
    ("file", 697, 72),
    ("contains", 915, 166),
    ("trains", 697, 216),
    ("versions", 300, 160),
    ("points_to", 342, 270),
    ("graph_runs", 342, 419),
    ("company_runs", 260, 499),
    ("fingerprint", 780, 427),
]
INFO_TITLE_POS = (30, 560)
INFO_VIEWBOX = (1050, 660)

GRAPH_TEXT = {
    "es": {
        "flow": {
            "client": ("Sistema del cliente", ["envía el pedido"]),
            "ip": ("Techo por IP", ["600 por minuto"]),
            "size": ("Tope de tamaño", ["25 MB archivo, 10 MB JSON"]),
            "company_limit": ("Límite por empresa", ["120 por minuto"]),
            "auth": ("Autenticación", ["header X-API-Key"]),
            "pricing_ep": ("DynamicPricing", ["/dynamic-pricing/price"]),
            "elasticity": ("Elasticidad", ["ajustada por contexto"]),
            "optimizer": ("Optimizador de precio", ["margen y variación diaria"]),
            "price": ("Precio recomendado", ["por SKU"]),
            "route_ep": ("SmartRoute", ["/smart-route/plan-routes"]),
            "savings": ("Armado de rutas", ["ahorros de Clarke-Wright"]),
            "feasible": ("Vehículos y horarios", ["2-opt y ventanas horarias"]),
            "routes": ("Rutas", ["y paradas sin asignar"]),
            "upload_ep": ("Carga de datos", ["/datasets/lead_match"]),
            "ingest": ("Ingesta", ["valida y deduplica"]),
            "csv": ("Archivo CSV", ["y registro del dataset"]),
            "train_ep": ("Entrenamiento", ["/lead-match/train"]),
            "training": ("Regresión logística", ["una por empresa"]),
            "registry": ("Registro de modelos", ["versiones y vigente"]),
            "match_ep": ("LeadMatch", ["/lead-match/match"]),
            "scoring": ("Scoring", ["modelo o heurística"]),
            "hungarian": ("Asignación", ["algoritmo húngaro"]),
            "assignments": ("Asignaciones", ["lead a vendedor"]),
            "graphs_ep": ("Grafos causales", ["/causal/graphs"]),
            "graph_check": ("Revisión del grafo", ["sin ciclos ni errores"]),
            "graph_store": ("Grafos guardados", ["con versiones"]),
            "run_store": ("Estimaciones guardadas", ["/causal/runs"]),
            "effects_ep": ("Estimar un efecto", ["/causal/effects"]),
            "adjustment": ("Qué ajustar", ["criterio de puerta trasera"]),
            "estimation": ("Estimación", ["AIPW y diagnósticos"]),
            "effect": ("Efecto", ["con intervalo y avisos"]),
            "experiments_ep": ("Probar un precio", ["/experiments/plan"]),
            "sample_size": ("Tamaño y reparto", ["al azar, por grupos"]),
            "comparison": ("Comparación", ["/experiments/analyze"]),
            "verdict": ("Conviene o no", ["ventas y ganancia"]),
        },
        "flow_labels": {
            "reads": "lee",
            "current": "modelo vigente",
            "uses_graph": "graph_id",
            "if_save": "si save: true",
        },
        "info": {
            "company": (
                "Empresa",
                [
                    "tabla companies",
                    "id, name, contact_email",
                    "api_key_hash, api_key_prefix",
                    "is_active, created_at",
                ],
            ),
            "dataset": (
                "Dataset",
                ["tabla datasets", "id, name, row_count, status", "content_hash, is_active", "file_path"],
            ),
            "csv": ("Archivo CSV", ["storage/datasets/<empresa>/", "lead_match/", "lo sube la empresa"]),
            "current": ("Versión vigente", ["current.json", "la que usa /lead-match/match"]),
            "model": (
                "Versión de modelo",
                ["storage/models/<empresa>/lead_match/", "versions/<versión>/", "model.joblib, metadata.json"],
            ),
            "train_cols": ("Columnas que entrenan", ["origin, time_on_site_minutes,", "company_size, converted"]),
            "unused_cols": ("Columnas sin uso al entrenar", ["lead_id, rep_id"]),
            "invitation": ("Invitación", ["tabla invitations", "la usa una sola empresa, al registrarse"]),
            "pricing_in": ("Datos de DynamicPricing", ["skus, purchase_events"]),
            "route_in": ("Datos de SmartRoute", ["depot, stops, vehicles"]),
            "match_in": ("Datos de LeadMatch", ["leads, reps"]),
            "effects_in": ("Datos para estimar", ["data"]),
            "experiments_in": ("Datos para probar", ["plan, sales"]),
            "graph": ("Grafo causal", ["tabla causal_graphs", "name, version", "variables y flechas"]),
            "run": (
                "Estimación",
                ["tabla causal_runs", "grafo, parámetros y resultado", "huella de los datos,", "nunca los datos"],
            ),
        },
        "info_labels": {
            "one_to_many": "1 a N",
            "file": "file_path",
            "contains": "contiene",
            "trains": "entrena",
            "versions": "1 a N",
            "points_to": "apunta a",
            "graph_runs": "1 a N",
            "company_runs": "1 a N",
            "fingerprint": "solo la huella",
        },
        "info_title": "Llegan en cada pedido y no se guardan",
        "legend": {
            "input": "Entrada",
            "control": "Control",
            "endpoint": "Ruta de la API",
            "process": "Proceso",
            "store": "Dato guardado",
            "output": "Respuesta",
        },
        "aria_flow": "Grafo de funcionamiento: recorrido de un pedido por los controles, los tres productos, el módulo causal y los experimentos",
        "aria_info": "Grafo de información: qué datos guarda la plataforma y cuáles no",
    },
    "en": {
        "flow": {
            "client": ("Client system", ["sends the request"]),
            "ip": ("Per-IP ceiling", ["600 per minute"]),
            "size": ("Size cap", ["25 MB file, 10 MB JSON"]),
            "company_limit": ("Per-company limit", ["120 per minute"]),
            "auth": ("Authentication", ["X-API-Key header"]),
            "pricing_ep": ("DynamicPricing", ["/dynamic-pricing/price"]),
            "elasticity": ("Elasticity", ["adjusted for context"]),
            "optimizer": ("Price optimizer", ["margin and daily variation"]),
            "price": ("Recommended price", ["per SKU"]),
            "route_ep": ("SmartRoute", ["/smart-route/plan-routes"]),
            "savings": ("Route building", ["Clarke-Wright savings"]),
            "feasible": ("Vehicles and schedule", ["2-opt and time windows"]),
            "routes": ("Routes", ["and unassigned stops"]),
            "upload_ep": ("Data upload", ["/datasets/lead_match"]),
            "ingest": ("Ingestion", ["validates and deduplicates"]),
            "csv": ("CSV file", ["and dataset record"]),
            "train_ep": ("Training", ["/lead-match/train"]),
            "training": ("Logistic regression", ["one per company"]),
            "registry": ("Model registry", ["versions and current"]),
            "match_ep": ("LeadMatch", ["/lead-match/match"]),
            "scoring": ("Scoring", ["model or heuristic"]),
            "hungarian": ("Assignment", ["Hungarian algorithm"]),
            "assignments": ("Assignments", ["lead to sales rep"]),
            "graphs_ep": ("Causal graphs", ["/causal/graphs"]),
            "graph_check": ("Graph check", ["no cycles or errors"]),
            "graph_store": ("Saved graphs", ["with versions"]),
            "run_store": ("Saved estimates", ["/causal/runs"]),
            "effects_ep": ("Estimate an effect", ["/causal/effects"]),
            "adjustment": ("What to adjust for", ["back-door criterion"]),
            "estimation": ("Estimation", ["AIPW and diagnostics"]),
            "effect": ("Effect", ["with interval and warnings"]),
            "experiments_ep": ("Test a price", ["/experiments/plan"]),
            "sample_size": ("Size and assignment", ["random, by group"]),
            "comparison": ("Comparison", ["/experiments/analyze"]),
            "verdict": ("Worth it or not", ["sales and profit"]),
        },
        "flow_labels": {
            "reads": "reads",
            "current": "current model",
            "uses_graph": "graph_id",
            "if_save": "if save: true",
        },
        "info": {
            "company": (
                "Company",
                [
                    "companies table",
                    "id, name, contact_email",
                    "api_key_hash, api_key_prefix",
                    "is_active, created_at",
                ],
            ),
            "dataset": (
                "Dataset",
                ["datasets table", "id, name, row_count, status", "content_hash, is_active", "file_path"],
            ),
            "csv": ("CSV file", ["storage/datasets/<company>/", "lead_match/", "uploaded by the company"]),
            "current": ("Current version", ["current.json", "the one /lead-match/match uses"]),
            "model": (
                "Model version",
                ["storage/models/<company>/lead_match/", "versions/<version>/", "model.joblib, metadata.json"],
            ),
            "train_cols": ("Training columns", ["origin, time_on_site_minutes,", "company_size, converted"]),
            "unused_cols": ("Columns unused in training", ["lead_id, rep_id"]),
            "invitation": ("Invitation", ["invitations table", "used by one company, at sign-up"]),
            "pricing_in": ("DynamicPricing data", ["skus, purchase_events"]),
            "route_in": ("SmartRoute data", ["depot, stops, vehicles"]),
            "match_in": ("LeadMatch data", ["leads, reps"]),
            "effects_in": ("Data to estimate", ["data"]),
            "experiments_in": ("Data for testing", ["plan, sales"]),
            "graph": ("Causal graph", ["causal_graphs table", "name, version", "variables and arrows"]),
            "run": (
                "Estimate",
                [
                    "causal_runs table",
                    "graph, parameters and result",
                    "fingerprint of the data,",
                    "never the data",
                ],
            ),
        },
        "info_labels": {
            "one_to_many": "1 to N",
            "file": "file_path",
            "contains": "contains",
            "trains": "trains",
            "versions": "1 to N",
            "points_to": "points to",
            "graph_runs": "1 to N",
            "company_runs": "1 to N",
            "fingerprint": "fingerprint only",
        },
        "info_title": "Sent with each request and not stored",
        "legend": {
            "input": "Input",
            "control": "Control",
            "endpoint": "API route",
            "process": "Process",
            "store": "Stored data",
            "output": "Response",
        },
        "aria_flow": "Operation graph: how a request moves through the controls, the three products, the causal module and the experiments",
        "aria_info": "Information graph: which data the platform stores and which it does not",
    },
}


def _node_svg(node: tuple, text: tuple[str, list[str]]) -> str:
    node_id, x, y, width, height, kind = node
    title, lines = text
    center = x + width / 2
    total = 18 + 15 * len(lines)
    first_baseline = y + (height - total) / 2 + 14
    parts = [
        f'<g class="node {kind}" data-node="{node_id}">',
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="8"/>',
        f'<text class="title" x="{center:g}" y="{first_baseline:g}">{escape(title)}</text>',
    ]
    for index, line in enumerate(lines):
        parts.append(
            f'<text class="sub" x="{center:g}" y="{first_baseline + 18 + 15 * index:g}">{escape(line)}</text>'
        )
    parts.append("</g>")
    return "".join(parts)


def _graph_svg(viewbox, nodes, edges, labels, texts, label_texts, aria, marker_id, extra="") -> str:
    width, height = viewbox
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape(aria)}">',
        f'<defs><marker id="{marker_id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        'orient="auto-start-reverse"><path class="arrow" d="M0 0 L10 5 L0 10 z"/></marker></defs>',
    ]
    parts.extend(f'<path class="edge" d="{d}" marker-end="url(#{marker_id})"/>' for d in edges)
    parts.extend(_node_svg(node, texts[node[0]]) for node in nodes)
    parts.extend(
        f'<text class="edge-label" x="{x}" y="{y}">{escape(label_texts[key])}</text>' for key, x, y in labels
    )
    parts.append(extra)
    parts.append("</svg>")
    return "".join(parts)


def flow_graph(lang: str) -> str:
    text = GRAPH_TEXT[lang]
    return _graph_svg(
        FLOW_VIEWBOX,
        FLOW_NODES,
        FLOW_EDGES,
        FLOW_LABELS,
        text["flow"],
        text["flow_labels"],
        text["aria_flow"],
        "af",
    )


def info_graph(lang: str) -> str:
    text = GRAPH_TEXT[lang]
    x, y = INFO_TITLE_POS
    title = f'<text class="band-title" x="{x}" y="{y}">{escape(text["info_title"])}</text>'
    return _graph_svg(
        INFO_VIEWBOX,
        INFO_NODES,
        INFO_EDGES,
        INFO_LABELS,
        text["info"],
        text["info_labels"],
        text["aria_info"],
        "ai",
        extra=title,
    )


def legend(lang: str) -> str:
    items = "".join(
        f'<li><span class="swatch {kind}"></span>{escape(label)}</li>'
        for kind, label in GRAPH_TEXT[lang]["legend"].items()
    )
    return f'<ul class="legend">{items}</ul>'


CSS = """
:root {
  --bg: #f6f7f9; --panel: #ffffff; --text: #1c2430; --muted: #5b6675; --line: #d9dee5;
  --accent: #1d4ed8; --code-bg: #eef1f5; --warn-bg: #fff6e5; --warn-line: #b7791f;
  --input: #e8eefc; --input-line: #3b5fc4; --control: #fdeee3; --control-line: #bf6a24;
  --endpoint: #e9e8fb; --endpoint-line: #5a50c2; --process: #eef1f5; --process-line: #66717f;
  --store: #e3f4ea; --store-line: #2c8050; --output: #fbf3d6; --output-line: #94790f;
  --muted-node: #f3f4f6; --muted-node-line: #9aa3af;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0f141b; --panel: #171e27; --text: #e6eaf0; --muted: #9ba7b6; --line: #2d3743;
    --accent: #8ab4ff; --code-bg: #212a35; --warn-bg: #2c2415; --warn-line: #d39e3e;
    --input: #1c2a4a; --input-line: #7f9ee8; --control: #3a281a; --control-line: #d98e50;
    --endpoint: #2a2750; --endpoint-line: #9a92ea; --process: #252d38; --process-line: #8e99a8;
    --store: #17352a; --store-line: #5cb98a; --output: #39310f; --output-line: #cdb23f;
    --muted-node: #20262f; --muted-node-line: #6d7785;
  }
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body { margin: 0; background: var(--bg); color: var(--text); line-height: 1.6; font-size: 16px;
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
header { background: var(--panel); border-bottom: 1px solid var(--line); padding: 28px 16px; }
.wrap { max-width: 960px; margin: 0 auto; padding: 0 16px; }
header .wrap { padding: 0; display: flex; gap: 16px; justify-content: space-between; align-items: flex-start; }
h1 { margin: 0 0 6px; font-size: 28px; line-height: 1.2; }
header p { margin: 0; color: var(--muted); }
.lang { flex-shrink: 0; font-weight: 600; }
nav { margin: 24px 0; padding: 16px 20px; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; }
nav ol { margin: 0; padding-left: 20px; columns: 2; column-gap: 32px; }
section { margin: 36px 0; }
h2 { font-size: 22px; margin: 0 0 12px; padding-bottom: 6px; border-bottom: 1px solid var(--line); }
h3 { font-size: 17px; margin: 22px 0 8px; }
a { color: var(--accent); }
code { font-family: ui-monospace, Consolas, Menlo, monospace; font-size: .9em; background: var(--code-bg);
  padding: 1px 5px; border-radius: 4px; overflow-wrap: anywhere; }
pre { background: var(--code-bg); padding: 14px; border-radius: 8px; overflow-x: auto; }
pre code { background: none; padding: 0; overflow-wrap: normal; }
.table { overflow-x: auto; margin: 12px 0; }
table { border-collapse: collapse; width: 100%; background: var(--panel); font-size: 15px; }
th, td { border: 1px solid var(--line); padding: 8px 10px; text-align: left; vertical-align: top; }
th { background: var(--code-bg); }
.note { background: var(--warn-bg); border-left: 4px solid var(--warn-line); padding: 12px 16px;
  border-radius: 4px; margin: 14px 0; }
.graph { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 12px; overflow-x: auto; }
.graph svg { display: block; width: 100%; min-width: 820px; height: auto; }
.node rect { stroke-width: 1.4; }
.node .title { font-size: 14px; font-weight: 650; fill: var(--text); text-anchor: middle; }
.node .sub { font-size: 12px; fill: var(--muted); text-anchor: middle; }
.input rect { fill: var(--input); stroke: var(--input-line); }
.control rect { fill: var(--control); stroke: var(--control-line); }
.endpoint rect { fill: var(--endpoint); stroke: var(--endpoint-line); }
.process rect { fill: var(--process); stroke: var(--process-line); }
.store rect { fill: var(--store); stroke: var(--store-line); }
.output rect { fill: var(--output); stroke: var(--output-line); }
.muted rect { fill: var(--muted-node); stroke: var(--muted-node-line); stroke-dasharray: 5 3; }
.edge { fill: none; stroke: var(--muted); stroke-width: 1.3; }
.arrow { fill: var(--muted); }
.edge-label { font-size: 12px; fill: var(--muted); text-anchor: middle; }
.band-title { font-size: 14px; font-weight: 650; fill: var(--text); }
.legend { list-style: none; display: flex; flex-wrap: wrap; gap: 6px 16px; margin: 10px 0 0; padding: 0;
  font-size: 14px; color: var(--muted); }
.legend li { display: flex; align-items: center; gap: 6px; }
.swatch { width: 14px; height: 14px; border-radius: 3px; border: 1.4px solid; display: inline-block; }
.swatch.input { background: var(--input); border-color: var(--input-line); }
.swatch.control { background: var(--control); border-color: var(--control-line); }
.swatch.endpoint { background: var(--endpoint); border-color: var(--endpoint-line); }
.swatch.process { background: var(--process); border-color: var(--process-line); }
.swatch.store { background: var(--store); border-color: var(--store-line); }
.swatch.output { background: var(--output); border-color: var(--output-line); }
footer { color: var(--muted); font-size: 14px; padding: 24px 0 48px; border-top: 1px solid var(--line); }
@media (max-width: 640px) { nav ol { columns: 1; } h1 { font-size: 24px; } }
"""

BODY_ES = """
<nav aria-label="Contenido"><ol>
<li><a href="#que-es">Qué es</a></li>
<li><a href="#inicio">Primeros pasos</a></li>
<li><a href="#ejemplo">Probar con un comercio simulado</a></li>
<li><a href="#funcionamiento">Cómo funciona</a></li>
<li><a href="#informacion">Qué datos maneja</a></li>
<li><a href="#pricing">DynamicPricing</a></li>
<li><a href="#experimentos">Probar un precio</a></li>
<li><a href="#route">SmartRoute</a></li>
<li><a href="#lead">LeadMatch</a></li>
<li><a href="#causal">Grafos causales</a></li>
<li><a href="#efectos">Estimar un efecto</a></li>
<li><a href="#datasets">Administrar datasets</a></li>
<li><a href="#limites">Límites y errores</a></li>
<li><a href="#limitaciones">Limitaciones actuales</a></li>
<li><a href="#operacion">Instalación</a></li>
</ol></nav>

<section id="que-es"><h2>1. Qué es</h2>
<p>Una API para empresas con tres productos de optimización. Cada empresa tiene su propia clave y sus datos quedan separados de los de las demás.</p>
<div class="table"><table>
<tr><th>Producto</th><th>Para qué sirve</th><th>Qué hay que mandarle</th></tr>
<tr><td><strong>DynamicPricing</strong></td><td>Recomendar el precio de cada producto</td><td>Costo, precio actual e historial de ventas, en cada pedido</td></tr>
<tr><td><strong>SmartRoute</strong></td><td>Planificar el reparto de una flota</td><td>Depósito, paradas con horario y vehículos, en cada pedido</td></tr>
<tr><td><strong>LeadMatch</strong></td><td>Asignar cada lead al vendedor más conveniente</td><td>Leads y vendedores; opcionalmente, un histórico para entrenar un modelo propio</td></tr>
</table></div>
<p>Los ejemplos usan <code>http://localhost:8000</code>: reemplazalo por la dirección donde esté instalada la API. La referencia completa de cada campo está en <a href="/docs">/docs</a>, con un pedido de ejemplo listo para probar en cada producto. Para probar desde el navegador sin escribir comandos, abrí el panel de pruebas en <a href="/dashboard">/dashboard</a>.</p>
</section>

<section id="inicio"><h2>2. Primeros pasos</h2>
<h3>Registrar la empresa</h3>
<pre><code>curl -X POST http://localhost:8000/api/v1/companies \\
  -H "Content-Type: application/json" \\
  -d '{"name": "Empresa Demo", "contact_email": "demo@empresa.com", "invitation_code": "TU_CODIGO"}'</code></pre>
<p>El código de invitación te lo da quien administra la plataforma. Sirve para una sola empresa y vence. Si la instalación tiene el alta abierta, no hace falta.</p>
<p>La respuesta trae el campo <code>api_key</code>.</p>
<div class="note"><strong>Guardá la clave en ese momento.</strong> Se muestra una sola vez, porque la plataforma guarda únicamente una huella que no permite recuperarla.</div>
<h3>Usar la clave</h3>
<p>Mandala en el header <code>X-API-Key</code> de cada pedido:</p>
<pre><code>curl http://localhost:8000/api/v1/companies/me -H "X-API-Key: TU_CLAVE"</code></pre>
<h3>Cambiar la clave</h3>
<p>Si creés que se filtró, generá otra. La anterior deja de funcionar en el momento, así que actualizá tus sistemas enseguida.</p>
<pre><code>curl -X POST http://localhost:8000/api/v1/companies/me/rotate-key -H "X-API-Key: TU_CLAVE"</code></pre>
<p>Para generar una nueva hace falta la clave vigente. Si la perdiste, tiene que intervenir quien administra la plataforma.</p>
</section>

<section id="ejemplo"><h2>3. Probar con un comercio simulado</h2>
<p>Casa Lumen es una tienda de iluminación inventada. Sus datos salen de reglas que elegimos, así que se sabe cuál es la respuesta correcta y podés compararla con la de la API. Descargá cada archivo y mandalo tal como está.</p>
<div class="table"><table>
<tr><th>Archivo</th><th>Dónde mandarlo</th><th>La verdad que tiene que encontrar</th></tr>
<tr><td><a href="/ejemplos/precios.json" download>precios.json</a></td><td><code>/dynamic-pricing/price</code></td><td>Elasticidades: lámpara −2,5, velador −3 y guirnalda −1,8. Los mejores precios son 20.000, 13.500 y 9.000; la guirnalda no llega en un día por el tope de variación. Del aplique hay solo 8 días: no alcanza, y mantiene el precio.</td></tr>
<tr><td><a href="/ejemplos/precios_sin_contexto.json" download>precios_sin_contexto.json</a></td><td><code>/dynamic-pricing/price</code></td><td>Los mismos datos, sin decir cuándo era temporada alta. Recomienda <strong>subir</strong> el velador, cuando conviene bajarlo.</td></tr>
<tr><td><a href="/ejemplos/reparto.json" download>reparto.json</a></td><td><code>/smart-route/plan-routes</code></td><td>Reparte 24 pedidos. <code>pedido-25</code> queda sin asignar, porque pesa más de lo que lleva cualquier vehículo.</td></tr>
<tr><td><a href="/ejemplos/leads_historico.csv" download>leads_historico.csv</a></td><td><code>/datasets/lead_match</code>, y después <code>/lead-match/train</code></td><td>Compran más los recomendados y los que pasan más tiempo en el sitio.</td></tr>
<tr><td><a href="/ejemplos/leads_nuevos.json" download>leads_nuevos.json</a></td><td><code>/lead-match/match</code></td><td>20 leads para 15 lugares: quedan 5 sin asignar. Probalo antes y después de entrenar.</td></tr>
<tr><td><a href="/ejemplos/descuento.json" download>descuento.json</a></td><td><code>/causal/effects</code></td><td>El descuento suma 4 ventas por día. La diferencia simple da cerca de 8, porque hay más descuentos cuando ya se vendía más.</td></tr>
<tr><td><a href="/ejemplos/experimento_plan.json" download>experimento_plan.json</a></td><td><code>/experiments/plan</code></td><td>Probar un espejo con luz, que todavía no tiene historial, a 22.500 en vez de 19.500: hacen falta menos de los 56 días que hay.</td></tr>
<tr><td><a href="/ejemplos/experimento_resultado.json" download>experimento_resultado.json</a></td><td><code>/experiments/analyze</code></td><td>Las ventas caen 12% y aun así <code>conviene</code>: la ganancia sube 23%.</td></tr>
</table></div>
<p>Los números no van a coincidir exactos: las ventas simuladas tienen azar, como las reales. Lo correcto es que el valor verdadero esté dentro del intervalo que informa la API, cuando lo hay.</p>
<pre><code>curl -X POST http://localhost:8000/api/v1/dynamic-pricing/price \\
  -H "X-API-Key: TU_CLAVE" -H "Content-Type: application/json" -d @precios.json</code></pre>
<p>También podés cargarlos desde el <a href="/dashboard">panel de pruebas</a>, con el botón «Cargar comercio simulado», para precios, reparto y leads.</p>
<p class="note">Que la API encuentre estas respuestas muestra que los cálculos funcionan, no que vayan a servir en un comercio real, donde nadie conoce la verdad y los datos son menos prolijos.</p>
</section>

<section id="funcionamiento"><h2>4. Cómo funciona</h2>
<p>Todo pedido pasa primero por cuatro controles, en este orden. Después sigue por una de las ocho líneas, según la ruta que se llamó.</p>
<div class="graph">{{FLOW}}</div>{{LEGEND}}
<h3>Cómo leer el grafo</h3>
<ul>
<li><strong>Controles (fila superior):</strong> frenan el abuso antes de gastar recursos y comprueban la clave. Si uno falla, el pedido termina ahí con un error (ver <a href="#limites">Límites y errores</a>).</li>
<li><strong>DynamicPricing y SmartRoute:</strong> calculan todo con lo que llega en el pedido y no guardan nada.</li>
<li><strong>Carga de datos y Entrenamiento:</strong> son opcionales y solo sirven a LeadMatch. El archivo subido alimenta a la regresión logística, que produce una versión nueva en el registro de modelos.</li>
<li><strong>LeadMatch:</strong> usa el modelo vigente de la empresa. Si todavía no hay ninguno, puntúa con una fórmula de respaldo y lo avisa con <code>used_default_scoring: true</code>.</li>
<li><strong>Grafos causales y Estimar un efecto:</strong> el grafo dice por qué variables ajustar y los datos dan el efecto. Podés mandar el grafo en el pedido o guardarlo y usar su <code>graph_id</code>. El resultado se guarda solo si lo pedís.</li>
<li><strong>Probar un precio:</strong> son dos pedidos. El primero calcula cuántas unidades hacen falta y las reparte; el segundo, cuando terminó el experimento, compara los dos precios (ver <a href="#experimentos">Probar un precio</a>).</li>
</ul>
</section>

<section id="informacion"><h2>5. Qué datos maneja</h2>
<p>La plataforma guarda los datos de la empresa, lo necesario para LeadMatch y los grafos y estimaciones causales que pidas guardar. Lo que se envía a DynamicPricing, a SmartRoute y a <code>/lead-match/match</code>, y los datos para probar un precio o estimar un efecto, se usan para responder y se descartan.</p>
<div class="graph">{{INFO}}</div>
<h3>Cómo leer el grafo</h3>
<ul>
<li><strong>Empresa:</strong> de la clave se guarda solo la huella (<code>api_key_hash</code>) y sus primeros caracteres (<code>api_key_prefix</code>), que sirven para reconocerla.</li>
<li><strong>Invitación:</strong> para quién es, cuándo vence y qué empresa la usó. Del código se guarda solo la huella.</li>
<li><strong>Dataset y Archivo CSV:</strong> una empresa puede tener varios datasets. La tabla describe cada uno y el archivo queda en una carpeta propia de la empresa.</li>
<li><strong>Columnas:</strong> el modelo aprende con cuatro columnas. <code>lead_id</code> y <code>rep_id</code> se aceptan en el archivo, pero no se usan para entrenar.</li>
<li><strong>Versión de modelo y Versión vigente:</strong> cada entrenamiento agrega una versión, con sus métricas y el dataset que usó. <code>current.json</code> indica cuál se usa: una versión nueva solo pasa a ser la vigente si no es peor (ver <a href="#lead">LeadMatch</a>).</li>
</ul>
</section>

<section id="pricing"><h2>6. DynamicPricing</h2>
<p>Estima cuánto cambia la demanda de cada producto según el precio y busca el precio más conveniente dentro de tus reglas.</p>
<pre><code>curl -X POST http://localhost:8000/api/v1/dynamic-pricing/price \\
  -H "X-API-Key: TU_CLAVE" -H "Content-Type: application/json" \\
  -d '{
    "skus": [{
      "sku_id": "sku-1", "base_cost": 100, "current_price": 150, "stock": 50,
      "min_margin_pct": 0.15, "max_daily_variation_pct": 0.10,
      "purchase_events": [
        {"price": 140, "quantity_sold": 30}, {"price": 150, "quantity_sold": 22},
        {"price": 160, "quantity_sold": 15}, {"price": 170, "quantity_sold": 9}
      ]
    }],
    "objective": "margin"
  }'</code></pre>
<div class="table"><table>
<tr><th>Campo</th><th>Significado</th></tr>
<tr><td><code>base_cost</code>, <code>current_price</code></td><td>Costo unitario y precio actual. Obligatorios.</td></tr>
<tr><td><code>purchase_events</code></td><td>Ventas anteriores: precio y cantidad. Incluí también los días sin ventas, con cantidad 0: muestran qué precio es demasiado alto. Hacen falta al menos 4 eventos, 2 con ventas, y 2 precios distintos.</td></tr>
<tr><td><code>context</code>, en cada evento</td><td>Opcional y muy recomendable: lo que influía a la vez en el precio y en las ventas, como <code>{"temporada_alta": true, "promo": "2x1"}</code>. Sin eso, si subís los precios en temporada alta, parece que subirlos no cuesta ventas. Todos los eventos llevan las mismas variables, y cada una exige 5 eventos más (una por categoría si es texto). No incluyas consecuencias del precio, como las visitas; ante la duda, revisalo con <a href="#causal">Grafos causales</a>.</td></tr>
<tr><td><code>current_context</code></td><td>Opcional: el contexto para el que pedís el precio. Sin definir, la venta esperada es el promedio de los contextos observados.</td></tr>
<tr><td><code>stock</code></td><td>Unidades disponibles: no se espera vender más que esto. Debe referirse al mismo período que <code>purchase_events</code>. Obligatorio.</td></tr>
<tr><td><code>min_margin_pct</code></td><td>Ganancia mínima <strong>sobre el costo</strong>. Por defecto, 0,15.</td></tr>
<tr><td><code>max_daily_variation_pct</code></td><td>Cuánto puede moverse el precio respecto del actual. Por defecto, 0,05.</td></tr>
<tr><td><code>competitor_price</code>, <code>max_competitor_premium_pct</code></td><td>Precio del competidor y cuánto por encima de él se puede vender. Por defecto, hasta 0,10 más. El margen mínimo y la variación diaria tienen prioridad.</td></tr>
<tr><td><code>objective</code></td><td><code>margin</code> busca la mayor ganancia esperada. <code>volume</code>, la mayor cantidad vendida; si el stock no alcanza, usa el precio más alto con el que igual se vende todo.</td></tr>
</table></div>
<h3>Cómo leer la respuesta</h3>
<ul>
<li><code>recommended_price</code>: el precio sugerido.</li>
<li><code>elasticity</code>: cuánto cambian las ventas, en %, por cada 1% que sube el precio. <code>adjusted_for</code> lista el contexto que se tuvo en cuenta.</li>
<li><code>elasticity_ci_95</code>: entre qué valores puede estar la elasticidad real, con 95% de confianza. Si es muy ancho o llega a cero, los datos no alcanzan: <code>constraints_applied</code> avisa <code>estimacion_debil</code> y conviene <a href="#experimentos">probar el precio</a> antes de aplicarlo.</li>
<li><code>used_default_elasticity</code>: si es <code>true</code>, no se pudo estimar la demanda; el motivo está en <code>constraints_applied</code>. Se mantiene el precio actual, ajustado solo si rompe una regla, y <code>expected_quantity</code> y <code>expected_profit</code> vienen vacíos. Sin stock también se mantiene el precio.</li>
<li><code>expected_margin_on_cost_pct</code>: ganancia sobre el costo; es la que se compara con <code>min_margin_pct</code>.</li>
<li><code>expected_margin_pct</code>: ganancia <strong>sobre el precio</strong>. Con costo 100 y precio 115, el primero da 15% y este, 13%.</li>
<li><code>constraints_applied</code>: las reglas aplicadas. Si chocan, gana el margen mínimo, después la variación diaria y por último el competidor, y lo indica acá.</li>
</ul>
</section>

<section id="experimentos"><h2>7. Probar un precio</h2>
<p>El historial de ventas puede engañar: si el precio subió justo en temporada alta, parece que subirlo no cuesta ventas. La forma más confiable de saberlo es un experimento: repartir al azar el precio actual y uno de prueba entre tiendas, zonas o días, y comparar.</p>
<h3>Paso 1: planificar</h3>
<p><code>POST /api/v1/experiments/plan</code> dice cuántas unidades hacen falta y qué precio va en cada una. Una unidad es una tienda, una zona o un día. No cambia los precios: eso lo hacés vos.</p>
<div class="table"><table>
<tr><th>Campo</th><th>Qué es</th></tr>
<tr><td><code>base_cost</code>, <code>current_price</code>, <code>test_price</code></td><td>Costo, precio actual y precio a probar, que tiene que respetar <code>min_margin_pct</code> (0.15 si no lo mandás)</td></tr>
<tr><td><code>units</code></td><td>Las unidades, con <code>unit_id</code> y, opcional, <code>stratum</code>: un grupo de unidades parecidas, como el tamaño de la tienda o el día de la semana. Cada grupo se reparte por mitades.</td></tr>
<tr><td><code>baseline_sales</code></td><td>Ventas pasadas al precio actual, una por unidad y del mismo largo que en el experimento. Con ellas se calcula cuánto varían las ventas solas. Incluí los ceros.</td></tr>
<tr><td><code>detectable_change_pct</code></td><td>Opcional: el cambio de ventas más chico que querés detectar; <code>-0.1</code> es una caída del 10%. Si no lo mandás, usa el que deja la ganancia igual.</td></tr>
<tr><td><code>alpha</code>, <code>power</code></td><td>Opcionales: riesgo de ver un efecto que no existe (0.05) y probabilidad de detectar uno real (0.8)</td></tr>
<tr><td><code>seed</code></td><td>Opcional: con la misma semilla sale el mismo reparto</td></tr>
</table></div>
<ul>
<li><code>enough_units</code>: si tus unidades alcanzan. <code>required_units</code> dice cuántas hacen falta y <code>achievable_change_pct</code>, el cambio más chico que podés detectar con las que tenés.</li>
<li><code>break_even_change_pct</code>: el cambio de ventas que deja la ganancia igual. Con costo 100, pasar de 150 a 165 conviene mientras las ventas caigan menos del 23%.</li>
<li><code>assignment</code>: el precio de cada unidad.</li>
</ul>
<h3>Paso 2: hacer el experimento</h3>
<p>Aplicá los precios tal como salieron, sin cambiar unidades de grupo. Guardá el pedido del paso 1: la plataforma no lo guarda y hace falta para el paso 3.</p>
<h3>Paso 3: analizar</h3>
<p><code>POST /api/v1/experiments/analyze</code> recibe <code>plan</code> (el pedido del paso 1, sin cambios) y <code>sales</code>: el <code>unit_id</code> y las ventas (<code>quantity_sold</code>) de cada unidad. El reparto se reconstruye solo.</p>
<ul>
<li><code>verdict</code>: <code>conviene</code>, <code>no_conviene</code> o <code>no_concluyente</code>, según la ganancia. El último no significa que los precios den lo mismo, sino que faltan datos para saberlo.</li>
<li><code>sales_change_pct</code> y <code>profit_change_pct</code>: cuánto cambiaron las ventas y la ganancia, cada uno con su intervalo.</li>
<li><code>elasticity</code>: la que surge del experimento, para comparar con la de DynamicPricing.</li>
<li><code>missing_units</code> y <code>warnings</code>: unidades sin datos y motivos para desconfiar.</li>
</ul>
<p class="note"><strong>Analizá una sola vez, al terminar.</strong> Mirar resultados parciales y cortar cuando dan bien lleva a ver efectos que no existen.</p>
</section>

<section id="route"><h2>8. SmartRoute</h2>
<p>Reparte las paradas entre los vehículos y define el orden de cada recorrido.</p>
<pre><code>curl -X POST http://localhost:8000/api/v1/smart-route/plan-routes \\
  -H "X-API-Key: TU_CLAVE" -H "Content-Type: application/json" \\
  -d '{
    "depot": {"lat": -34.6037, "lon": -58.3816},
    "stops": [
      {"stop_id": "s1", "location": {"lat": -34.61, "lon": -58.38}, "demand": 5,
       "time_window_start_min": 0, "time_window_end_min": 240},
      {"stop_id": "s2", "location": {"lat": -34.60, "lon": -58.40}, "demand": 8,
       "time_window_start_min": 0, "time_window_end_min": 240}
    ],
    "vehicles": [{"vehicle_id": "v1", "capacity": 20}]
  }'</code></pre>
<p>Los horarios se expresan en <strong>minutos desde el inicio del turno</strong>. Valores por defecto: 5 minutos por parada, 30 km/h y 480 minutos de duración máxima por ruta, incluido el regreso al depósito.</p>
<h3>Cómo leer la respuesta</h3>
<ul>
<li><code>routes</code>: para cada vehículo, sus paradas en orden, con llegada y salida, distancia, duración hasta volver al depósito y carga.</li>
<li><code>unassigned_stops</code>: las paradas que no entraron en ningún vehículo por capacidad, horario o duración. <strong>Revisalo siempre</strong> y resolvé esas paradas de otra forma.</li>
</ul>
</section>

<section id="lead"><h2>9. LeadMatch</h2>
<p>Estima la probabilidad de que cada lead compre y lo asigna al vendedor que más suma, sin superar la capacidad de cada uno. Funciona desde el primer día; con tu histórico puede puntuar según tus propios resultados.</p>
<h3>Paso 1 (opcional): subir el histórico</h3>
<p>Archivo <code>.csv</code>, <code>.tsv</code> o <code>.txt</code> de hasta 25 MB. Se aceptan los CSV de Excel en español. Las columnas <code>origin</code>, <code>time_on_site_minutes</code> y <code>company_size</code> describen al lead; <code>converted</code> indica si compró (<code>1</code>/<code>0</code>, <code>sí</code>/<code>no</code>, <code>yes</code>/<code>no</code> o <code>true</code>/<code>false</code>).</p>
<pre><code>curl -X POST http://localhost:8000/api/v1/datasets/lead_match \\
  -H "X-API-Key: TU_CLAVE" -F "file=@leads.csv"</code></pre>
<h3>Paso 2 (opcional): entrenar</h3>
<p>Hacen falta al menos 20 filas completas, con casos de <code>0</code> y de <code>1</code>. Usá el <code>id</code> que devolvió el paso anterior.</p>
<pre><code>curl -X POST http://localhost:8000/api/v1/lead-match/train \\
  -H "X-API-Key: TU_CLAVE" -H "Content-Type: application/json" -d '{"dataset_id": 1}'</code></pre>
<p>La respuesta incluye <code>metrics.auc</code>: 0,5 equivale a puntuar al azar, y cuanto más cerca de 1, mejor.</p>
<p><strong>Entrenar no siempre cambia el modelo en uso.</strong> La versión nueva queda guardada, pero solo pasa a ser la vigente si su AUC llega a 0,55 y no es peor que el del modelo actual medido sobre las mismas filas. Mirá <code>promoted</code> y <code>promotion_reason</code> en la respuesta.</p>
<h3>Paso 3: asignar</h3>
<pre><code>curl -X POST http://localhost:8000/api/v1/lead-match/match \\
  -H "X-API-Key: TU_CLAVE" -H "Content-Type: application/json" \\
  -d '{
    "leads": [{"lead_id": "l1", "origin": "paid_ads", "time_on_site_minutes": 22, "company_size": 300}],
    "reps": [{"rep_id": "r1", "capacity": 2}, {"rep_id": "r2", "capacity": 3, "specialties": ["paid_ads"]}]
  }'</code></pre>
<p>Por vendedor podés indicar <code>historical_close_rate</code> (por defecto, 0,5) y <code>specialties</code>, que multiplican el puntaje por <code>specialty_bonus</code> (por defecto, 1,2).</p>
<h3>Cómo leer la respuesta</h3>
<ul>
<li><code>assignments</code>: lead, vendedor, probabilidad de compra y puntaje.</li>
<li><code>unmatched_leads</code>: leads sin vendedor por falta de capacidad.</li>
<li><code>used_default_scoring</code>: <code>true</code> significa que se usó la fórmula de respaldo en lugar de un modelo propio.</li>
</ul>
<h3>Ver las versiones y volver a una anterior</h3>
<p>Para listar las versiones, con sus métricas y cuál está vigente:</p>
<pre><code>curl http://localhost:8000/api/v1/lead-match/models -H "X-API-Key: TU_CLAVE"</code></pre>
<p>Para dejar vigente una versión, ya sea una anterior o una que el entrenamiento no promovió:</p>
<pre><code>curl -X POST http://localhost:8000/api/v1/lead-match/models/{version_id}/promote -H "X-API-Key: TU_CLAVE"</code></pre>
<p>Se conservan las últimas 20 versiones. Las más viejas se borran al entrenar, salvo la vigente.</p>
</section>

<section id="causal"><h2>10. Grafos causales</h2>
<p>Sirven para saber, antes de medir un efecto, si los datos que tenés alcanzan y por qué variables hay que ajustar. Por ejemplo: si en temporada alta subís el precio y también vendés más, comparar precios y ventas sin tener en cuenta la temporada da un resultado engañoso.</p>
<p>Vos describís qué variable influye en cuál. En este paso la API no recibe datos ni calcula el efecto: solo revisa el grafo.</p>
<h3>Revisar el grafo</h3>
<p><code>POST /api/v1/causal/dag/validate</code> recibe <code>nodes</code> (variables) y <code>edges</code> (flechas de causa a efecto). Informa todos los problemas juntos: ciclos, repeticiones y variables sin declarar. Marcá con <code>"observed": false</code> las que influyen pero no podés medir: declararlas es lo que permite detectar que falta un dato.</p>
<h3>Saber por qué variables ajustar</h3>
<pre><code>curl -X POST http://localhost:8000/api/v1/causal/dag/identify \\
  -H "X-API-Key: TU_CLAVE" -H "Content-Type: application/json" \\
  -d '{
    "dag": {
      "nodes": [{"name": "temporada"}, {"name": "precio"}, {"name": "visitas"}, {"name": "ventas"}],
      "edges": [
        {"source": "temporada", "target": "precio"}, {"source": "temporada", "target": "ventas"},
        {"source": "precio", "target": "visitas"}, {"source": "visitas", "target": "ventas"}
      ]
    },
    "treatment": "precio", "outcome": "ventas", "proposed_adjustment": ["visitas"]
  }'</code></pre>
<p>En este ejemplo hay que ajustar por <code>temporada</code>, y la propuesta de ajustar por <code>visitas</code> se rechaza, porque son parte del efecto del precio.</p>
<h3>Cómo leer la respuesta</h3>
<ul>
<li><code>identifiable_by_backdoor</code>: <code>true</code> si alcanza con ajustar por variables que podés medir. <code>false</code> no descarta otros métodos, como un experimento.</li>
<li><code>adjustment_set</code>: las variables por las que ajustar. Una lista vacía significa que no hace falta; puede haber otros conjuntos igual de válidos.</li>
<li><code>open_path</code>: si no se puede, el camino de confusión que queda abierto.</li>
<li><code>not_adjustable</code>: consecuencias del tratamiento, por las que no conviene ajustar.</li>
<li><code>proposed_adjustment</code>: si mandaste una propuesta, indica si es válida y qué le falta o le sobra.</li>
</ul>
<h3>Guardar un grafo</h3>
<p>Así no hace falta mandarlo entero en cada pedido. Guardalo con un nombre y después usá <code>"graph_id"</code> en lugar de <code>"dag"</code>, tanto en <code>/causal/dag/identify</code> como en <code>/causal/effects</code>.</p>
<div class="table"><table>
<tr><th>Acción</th><th>Ruta</th><th>Detalle</th></tr>
<tr><td>Guardar</td><td><code>POST /api/v1/causal/graphs</code></td><td>Recibe <code>name</code> y <code>dag</code>. Si el nombre ya existe, crea la versión siguiente; las anteriores no cambian.</td></tr>
<tr><td>Listar</td><td><code>GET /api/v1/causal/graphs</code></td><td>Todas las versiones, con su <code>id</code>.</td></tr>
<tr><td>Ver</td><td><code>GET /api/v1/causal/graphs/{id}</code></td><td>El grafo completo.</td></tr>
<tr><td>Borrar</td><td><code>DELETE /api/v1/causal/graphs/{id}</code></td><td>Borra una versión, sin vuelta atrás. Si una estimación guardada la usa, responde 409.</td></tr>
</table></div>
<div class="note"><strong>La respuesta vale lo que valga el grafo.</strong> La API no puede saber si olvidaste una causa: solo trabaja con lo que declarás.</div>
</section>

<section id="efectos"><h2>11. Estimar un efecto</h2>
<p><code>POST /api/v1/causal/effects</code> responde cuánto cambia un resultado por una acción que se hizo o no se hizo (por ejemplo, un descuento), descontando lo que se explica por otras causas. Usa el grafo para decidir por qué variables ajustar.</p>
<p>En <a href="/docs">/docs</a> hay un pedido de ejemplo listo para probar: 240 días simulados en los que un descuento suma 5 ventas. La comparación simple da 8,9, porque en temporada alta hay más descuentos y también más ventas; la estimación ajustada da cerca de 5.</p>
<h3>Qué mandar</h3>
<div class="table"><table>
<tr><th>Campo</th><th>Significado</th></tr>
<tr><td><code>dag</code>, <code>treatment</code>, <code>outcome</code></td><td>El grafo, la acción y el resultado, igual que en <code>/causal/dag/identify</code>. En vez de <code>dag</code> podés mandar <code>graph_id</code>.</td></tr>
<tr><td><code>data</code></td><td>Una lista por variable, todas del mismo largo. La acción vale 0 o 1. Los textos se toman como categorías.</td></tr>
<tr><td><code>adjustment_set</code></td><td>Opcional: por qué variables ajustar. Tiene que ser válido según el grafo.</td></tr>
<tr><td><code>negative_control_outcome</code></td><td>Opcional y muy recomendable: algo que la acción no pudo cambiar, como las ventas del mes anterior. Si aparece un efecto ahí, falta alguna causa.</td></tr>
<tr><td><code>save</code>, <code>label</code></td><td>Opcionales: <code>"save": true</code> guarda la estimación y <code>label</code> le pone un nombre.</td></tr>
</table></div>
<h3>Cómo leer la respuesta</h3>
<ul>
<li><code>ate</code> y <code>ci_95</code>: el efecto promedio y su intervalo de confianza. Si el intervalo incluye el cero, los datos no alcanzan para afirmar que hay efecto.</li>
<li><code>unadjusted_difference</code>: la comparación simple entre grupos, para ver cuánto cambió el ajuste.</li>
<li><code>overlap</code>: si los dos grupos son comparables. Si no lo son, la API responde 422 en vez de un número.</li>
<li><code>balance</code>: qué tan parecidos quedan los grupos después de ajustar. Conviene menos de 0,1.</li>
<li><code>placebo</code>: el efecto de una acción inventada, que debe dar cero. Controla el cálculo, no las causas omitidas.</li>
<li><code>e_value</code>: qué tan fuerte tendría que ser una causa omitida para explicar todo el efecto. Cerca de 1, alcanza con una muy débil.</li>
<li><code>warnings</code>: lo que conviene revisar antes de usar el resultado.</li>
</ul>
<h3>Guardar la estimación</h3>
<p>Con <code>"save": true</code>, la respuesta trae un <code>run_id</code>. Quedan guardados el grafo, los parámetros y el resultado, para revisar más adelante cómo se llegó a un número.</p>
<div class="table"><table>
<tr><th>Acción</th><th>Ruta</th><th>Detalle</th></tr>
<tr><td>Listar</td><td><code>GET /api/v1/causal/runs</code></td><td>Efecto, intervalo y cantidad de avisos de cada una.</td></tr>
<tr><td>Ver</td><td><code>GET /api/v1/causal/runs/{id}</code></td><td>El pedido sin los datos, en <code>request</code>, y la respuesta completa, en <code>result</code>.</td></tr>
<tr><td>Borrar</td><td><code>DELETE /api/v1/causal/runs/{id}</code></td><td>Sin vuelta atrás.</td></tr>
</table></div>
<p><strong>Los datos no se guardan</strong>, solo una huella: <code>data_fingerprint</code>. Para repetir una estimación, mandá otra vez <code>request</code> con los mismos datos; si la huella y <code>method_version</code> coinciden, el resultado es el mismo. Los nombres de las variables y de sus categorías sí quedan guardados: no uses datos personales como categorías.</p>
<div class="note"><strong>Ningún control detecta con certeza una causa que no declaraste.</strong> Para una decisión importante, un experimento con asignación al azar es más confiable.</div>
</section>

<section id="datasets"><h2>12. Administrar datasets</h2>
<div class="table"><table>
<tr><th>Acción</th><th>Ruta</th><th>Detalle</th></tr>
<tr><td>Subir</td><td><code>POST /api/v1/datasets/lead_match</code></td><td>Un archivo idéntico a otro ya subido no se duplica.</td></tr>
<tr><td>Listar</td><td><code>GET /api/v1/datasets/lead_match</code></td><td><code>is_active</code> marca el vigente.</td></tr>
<tr><td>Ver las primeras filas</td><td><code>GET /api/v1/datasets/lead_match/{id}/preview</code></td><td>Muestra hasta 20 filas.</td></tr>
<tr><td>Reemplazar</td><td><code>PUT /api/v1/datasets/lead_match/{id}</code></td><td>Corrige el contenido y conserva el mismo <code>id</code>.</td></tr>
<tr><td>Marcar como vigente</td><td><code>POST /api/v1/datasets/lead_match/{id}/activate</code></td><td>Es informativo: para entrenar siempre se indica el <code>dataset_id</code>.</td></tr>
<tr><td>Borrar</td><td><code>DELETE /api/v1/datasets/lead_match/{id}</code></td><td>Borra el archivo y el registro, sin vuelta atrás. No afecta a los modelos ya entrenados.</td></tr>
</table></div>
<p>Cada empresa puede tener hasta 50 datasets y 500 MB en total. Al llegar al tope, borrá los que ya no uses o reemplazá uno existente.</p>
</section>

<section id="limites"><h2>13. Límites y errores</h2>
<div class="table"><table>
<tr><th>Límite</th><th>Valor</th></tr>
<tr><td>Pedidos por empresa</td><td>120 por minuto; <code>/train</code>, 5; subir o reemplazar datasets, 10</td></tr>
<tr><td>Pedidos por IP</td><td>600 por minuto. <code>/health</code> no cuenta, para que un monitor pueda consultarla seguido</td></tr>
<tr><td>Altas y cambios de clave por IP</td><td>10 por hora cada uno</td></tr>
<tr><td>Tamaño</td><td>25 MB por archivo y 10 MB por pedido JSON</td></tr>
<tr><td>DynamicPricing</td><td>500 productos y 5.000 ventas por producto; 10 variables de contexto; precios y costos entre 0,0001 y 1.000.000.000; hasta 1.000.000.000 de unidades en stock o ventas</td></tr>
<tr><td>Probar un precio</td><td>De 20 a 5.000 unidades; 50 grupos; al menos 14 ventas pasadas; precios que difieran en 1% o más</td></tr>
<tr><td>SmartRoute</td><td>100 paradas y 100 vehículos; horarios de hasta 10.000.000 de minutos</td></tr>
<tr><td>Grafos causales</td><td>50 variables y 500 flechas; 200 versiones guardadas por empresa</td></tr>
<tr><td>Estimar un efecto</td><td>De 50 observaciones por grupo a 50.000 en total; 10 del grupo más chico por variable de ajuste; 20 categorías por variable; 10 pedidos por minuto; 500 estimaciones guardadas por empresa</td></tr>
<tr><td>LeadMatch</td><td>1.000 leads, 200 vendedores y 2.000.000 de combinaciones de lead por cupo; hasta 100 <code>specialties</code> por vendedor, de 100 caracteres cada una; <code>time_on_site_minutes</code> hasta 10.080 (una semana) y <code>company_size</code> hasta 10.000.000, también en el histórico para entrenar</td></tr>
</table></div>
<div class="table"><table>
<tr><th>Código</th><th>Qué pasó</th><th>Qué hacer</th></tr>
<tr><td>400</td><td>El archivo no es válido o no parece un dataset de leads</td><td>Revisá el formato y las columnas</td></tr>
<tr><td>401</td><td>Falta la clave o no es válida</td><td>Revisá el header <code>X-API-Key</code></td></tr>
<tr><td>403</td><td>Para registrarse hace falta una invitación, y el código falta, está mal, venció o ya se usó</td><td>Pedile uno a quien administra la plataforma</td></tr>
<tr><td>404</td><td>El dataset, el grafo o la estimación no existe o es de otra empresa</td><td>Revisá el <code>id</code></td></tr>
<tr><td>409</td><td>El email ya está registrado, se llegó a un tope de lo que se puede guardar, el archivo de un dataset ya no está en el servidor o el grafo que querés borrar está en uso</td><td>Usá la clave existente, borrá lo que no uses o volvé a subir el archivo con <code>PUT</code></td></tr>
<tr><td>413</td><td>El archivo o el pedido es demasiado grande</td><td>Reducilo o dividilo</td></tr>
<tr><td>422</td><td>Faltan datos, tienen un formato incorrecto (por ejemplo, <code>Infinity</code> o <code>NaN</code> en un número) o el pedido supera un tope</td><td>El detalle de la respuesta indica el campo o la columna</td></tr>
<tr><td>429</td><td>Se superó un límite de pedidos</td><td>Esperá y reintentá</td></tr>
</table></div>
</section>

<section id="limitaciones"><h2>14. Limitaciones actuales</h2>
<p>Conviene conocerlas antes de usar los resultados en una decisión real.</p>
<h3>DynamicPricing</h3>
<ul>
<li>Solo tiene en cuenta la temporada, las promociones u otras causas si las mandás en <code>context</code>. <strong>Sin contexto, la recomendación puede quedar muy por encima del mejor precio.</strong></li>
<li>Supone que el contexto cambia el nivel de ventas, pero no cuánto pesa el precio. Con pocos eventos o ventas muy variables, la estimación es débil: mirá <code>elasticity_ci_95</code>. Ese margen no cubre lo que falte en <code>context</code>.</li>
<li>El competidor solo funciona como techo: no hace bajar el precio si ya estás por debajo de ese límite.</li>
</ul>
<h3>Probar un precio</h3>
<ul>
<li>Compara un producto y dos precios por vez, y mide solo ese producto: si sus clientes se pasan a otro de los tuyos, no lo ve.</li>
<li>Supone que una unidad no afecta a otra. Falla si la gente espera el día barato o va a la tienda más barata; en ese caso, usá zonas alejadas o semanas enteras.</li>
<li>El tamaño es una aproximación basada en tus ventas pasadas. Con grupos suele pedir unidades de más, porque no descuenta la diferencia entre ellos.</li>
<li>No detecta si los precios no se aplicaron como decía el plan.</li>
</ul>
<h3>SmartRoute</h3>
<ul>
<li>Calcula en línea recta y a velocidad constante, sin calles ni tránsito: <strong>los tiempos reales serán mayores</strong>, así que conviene dejar margen en las ventanas horarias.</li>
<li>Busca una buena solución, no necesariamente la mejor posible. Una parada que figura sin asignar podría entrar con otra distribución de las rutas.</li>
<li>Todas las rutas salen del depósito al inicio del turno y hay un solo depósito.</li>
</ul>
<h3>LeadMatch</h3>
<ul>
<li>El modelo usa solo tres datos del lead: origen, tiempo en el sitio y tamaño de la empresa. No aprende del historial de cada vendedor: la tasa de cierre y las especialidades las informás vos.</li>
<li>Promover una versión no prueba que funcione bien con leads futuros: el AUC se mide con datos históricos.</li>
</ul>
<h3>Cuenta</h3>
<ul>
<li>El alta no verifica el email. El error 409 permite saber si un email ya está registrado; con el alta por invitación, solo a quien tiene un código válido. El email no distingue mayúsculas: se guarda en minúsculas.</li>
<li>El historial de modelos guarda las últimas 20 versiones por empresa, y el espacio para datasets es de 50 archivos y 500 MB por empresa.</li>
</ul>
<h3>Grafos causales y efectos</h3>
<ul>
<li>Solo se busca el ajuste por puerta trasera, para el efecto total de una acción de sí o no. No sirven todavía para acciones graduales, como distintos niveles de precio.</li>
<li>Los modelos captan relaciones rectas, curvas simples, quiebres y combinaciones de a dos variables, según el tamaño de la muestra. Una relación muy abrupta o con valores extremos puede sesgar el resultado sin que aparezca un aviso.</li>
<li>El intervalo supone observaciones independientes. Con muchas filas del mismo cliente o producto, sale más angosto de lo que corresponde.</li>
<li>Los datos nunca se guardan: para repetir una estimación tenés que conservarlos vos.</li>
<li>DynamicPricing y LeadMatch no toman estos grafos ni estas estimaciones: el contexto para los precios lo elegís vos.</li>
</ul>
</section>

<section id="operacion"><h2>15. Instalación</h2>
<p>Para quien instala la plataforma. Requiere Python 3.11.</p>
<pre><code>pip install -r requirements.txt
cp .env.example .env
python migrar.py
uvicorn app.main:app</code></pre>
<ul>
<li><strong>Base existente:</strong> hacé un backup y corré <code>python migrar.py</code> antes de arrancar la versión nueva; la imagen de Docker lo hace sola. Las claves emitidas siguen funcionando, pero esa migración no se puede revertir. Si dos empresas comparten email (sin distinguir mayúsculas), la migración se detiene sin cambios y lista los repetidos.</li>
<li><strong>Producción:</strong> con <code>ENV=production</code>, que la imagen de Docker ya trae, la API no arranca sin PostgreSQL o sin una carpeta <code>storage/</code> escribible. <code>/health</code> responde 503 si la base no contesta.</li>
<li><strong>Alta de empresas:</strong> en producción es por invitación. Creá un código para cada una con <code>python invitar.py "Nombre"</code>; se muestra una sola vez y vence a los 30 días (<code>--dias</code> lo cambia). <code>--listar</code> muestra las invitaciones y <code>--anular ID</code> borra una sin usar. En desarrollo el alta es abierta; <code>OPEN_REGISTRATION</code> (<code>true</code> o <code>false</code>) lo cambia en cualquiera de los dos casos.</li>
<li><strong>Detrás de un proxy o PaaS:</strong> definí <code>CLIENT_IP_HEADER</code> o <code>TRUSTED_PROXY_HOPS</code> (ver <code>.env.example</code>). Si no, todos los clientes comparten los límites por IP.</li>
<li><strong>Archivos:</strong> los datasets y modelos se guardan en <code>storage/</code>. En un PaaS, montá ahí un volumen persistente o se perderán al redesplegar.</li>
<li><strong>Cuotas:</strong> <code>MAX_DATASETS_PER_COMPANY</code>, <code>MAX_DATASET_STORAGE_BYTES_PER_COMPANY</code> y <code>MAX_MODEL_VERSIONS</code> cambian los topes por empresa.</li>
<li><strong>Varias instancias:</strong> los contadores de límites están en memoria de cada proceso. Para compartirlos hace falta un almacenamiento común, como Redis.</li>
</ul>
</section>
"""

BODY_EN = """
<nav aria-label="Contents"><ol>
<li><a href="#what">What it is</a></li>
<li><a href="#start">Getting started</a></li>
<li><a href="#example">Try it with a simulated shop</a></li>
<li><a href="#operation">How it works</a></li>
<li><a href="#information">What data it handles</a></li>
<li><a href="#pricing">DynamicPricing</a></li>
<li><a href="#experiments">Testing a price</a></li>
<li><a href="#route">SmartRoute</a></li>
<li><a href="#lead">LeadMatch</a></li>
<li><a href="#causal">Causal graphs</a></li>
<li><a href="#effects">Estimating an effect</a></li>
<li><a href="#datasets">Managing datasets</a></li>
<li><a href="#limits">Limits and errors</a></li>
<li><a href="#limitations">Current limitations</a></li>
<li><a href="#install">Installation</a></li>
</ol></nav>

<section id="what"><h2>1. What it is</h2>
<p>An API for businesses with three optimization products. Each company has its own key, and its data is kept separate from everyone else's.</p>
<div class="table"><table>
<tr><th>Product</th><th>What it does</th><th>What you send it</th></tr>
<tr><td><strong>DynamicPricing</strong></td><td>Recommends a price for each product</td><td>Cost, current price and sales history, on every request</td></tr>
<tr><td><strong>SmartRoute</strong></td><td>Plans deliveries for a fleet</td><td>Depot, stops with time windows and vehicles, on every request</td></tr>
<tr><td><strong>LeadMatch</strong></td><td>Assigns each lead to the best-suited sales rep</td><td>Leads and sales reps; optionally, a history to train your own model</td></tr>
</table></div>
<p>The examples use <code>http://localhost:8000</code>: replace it with the address where the API is installed. The full reference for every field is at <a href="/docs">/docs</a>, with a ready-to-try example request for each product. To try it from the browser without typing commands, open the test panel at <a href="/dashboard">/dashboard</a>.</p>
</section>

<section id="start"><h2>2. Getting started</h2>
<h3>Register your company</h3>
<pre><code>curl -X POST http://localhost:8000/api/v1/companies \\
  -H "Content-Type: application/json" \\
  -d '{"name": "Demo Company", "contact_email": "demo@company.com", "invitation_code": "YOUR_CODE"}'</code></pre>
<p>The platform administrator gives you the invitation code. It works for one company only and it expires. If the installation has open sign-up, you do not need it.</p>
<p>The response includes the <code>api_key</code> field.</p>
<div class="note"><strong>Save the key right away.</strong> It is shown only once, because the platform stores just a fingerprint that cannot be turned back into the key.</div>
<h3>Use the key</h3>
<p>Send it in the <code>X-API-Key</code> header of every request:</p>
<pre><code>curl http://localhost:8000/api/v1/companies/me -H "X-API-Key: YOUR_KEY"</code></pre>
<h3>Change the key</h3>
<p>If you think it has leaked, generate another one. The old key stops working immediately, so update your systems straight away.</p>
<pre><code>curl -X POST http://localhost:8000/api/v1/companies/me/rotate-key -H "X-API-Key: YOUR_KEY"</code></pre>
<p>Generating a new key requires the current one. If you have lost it, the platform administrator has to step in.</p>
</section>

<section id="example"><h2>3. Try it with a simulated shop</h2>
<p>Casa Lumen is a made-up lighting shop. Its data comes from rules we chose, so the correct answer is known and you can compare it with the API's. Download each file and send it as it is.</p>
<div class="table"><table>
<tr><th>File</th><th>Where to send it</th><th>The truth it has to find</th></tr>
<tr><td><a href="/ejemplos/precios.json" download>precios.json</a></td><td><code>/dynamic-pricing/price</code></td><td>Elasticities: desk lamp (lampara) −2.5, bedside lamp (velador) −3 and string lights (guirnalda) −1.8. The best prices are 20,000, 13,500 and 9,000; the string lights cannot get there in one day because of the variation cap. The wall light (aplique) has only 8 days: not enough, so it keeps its price.</td></tr>
<tr><td><a href="/ejemplos/precios_sin_contexto.json" download>precios_sin_contexto.json</a></td><td><code>/dynamic-pricing/price</code></td><td>The same data, without saying when it was high season. It recommends <strong>raising</strong> the bedside lamp, when lowering it is better.</td></tr>
<tr><td><a href="/ejemplos/reparto.json" download>reparto.json</a></td><td><code>/smart-route/plan-routes</code></td><td>It delivers 24 orders. <code>pedido-25</code> is left unassigned because it weighs more than any vehicle can carry.</td></tr>
<tr><td><a href="/ejemplos/leads_historico.csv" download>leads_historico.csv</a></td><td><code>/datasets/lead_match</code>, then <code>/lead-match/train</code></td><td>Referred leads and those who spend longer on the site buy more.</td></tr>
<tr><td><a href="/ejemplos/leads_nuevos.json" download>leads_nuevos.json</a></td><td><code>/lead-match/match</code></td><td>20 leads for 15 slots: 5 are left unassigned. Try it before and after training.</td></tr>
<tr><td><a href="/ejemplos/descuento.json" download>descuento.json</a></td><td><code>/causal/effects</code></td><td>The discount adds 4 sales per day. The simple difference gives about 8, because there are more discounts when sales were already higher.</td></tr>
<tr><td><a href="/ejemplos/experimento_plan.json" download>experimento_plan.json</a></td><td><code>/experiments/plan</code></td><td>Testing a lighted mirror, which has no history yet, at 22,500 instead of 19,500: it needs fewer than the 56 days available.</td></tr>
<tr><td><a href="/ejemplos/experimento_resultado.json" download>experimento_resultado.json</a></td><td><code>/experiments/analyze</code></td><td>Sales drop 12% and it still pays off (<code>conviene</code>): profit goes up 23%.</td></tr>
</table></div>
<p>The numbers will not match exactly: simulated sales include chance, like real ones. What matters is that the true value falls within the interval the API reports, when there is one.</p>
<pre><code>curl -X POST http://localhost:8000/api/v1/dynamic-pricing/price \\
  -H "X-API-Key: YOUR_KEY" -H "Content-Type: application/json" -d @precios.json</code></pre>
<p>You can also load them from the <a href="/dashboard">test panel</a> (in Spanish), with the «Cargar comercio simulado» button, for prices, delivery and leads.</p>
<p class="note">The API finding these answers shows that the calculations work, not that they will be useful in a real shop, where nobody knows the truth and data is messier.</p>
</section>

<section id="operation"><h2>4. How it works</h2>
<p>Every request first goes through four controls, in this order. It then follows one of the eight lines, depending on the route called.</p>
<div class="graph">{{FLOW}}</div>{{LEGEND}}
<h3>How to read the graph</h3>
<ul>
<li><strong>Controls (top row):</strong> they stop abuse before resources are spent and check the key. If one fails, the request ends there with an error (see <a href="#limits">Limits and errors</a>).</li>
<li><strong>DynamicPricing and SmartRoute:</strong> they calculate everything from the request itself and store nothing.</li>
<li><strong>Data upload and Training:</strong> these are optional and only serve LeadMatch. The uploaded file feeds the logistic regression, which produces a new version in the model registry.</li>
<li><strong>LeadMatch:</strong> it uses the company's current model. If there is none yet, it scores with a fallback formula and says so with <code>used_default_scoring: true</code>.</li>
<li><strong>Causal graphs and Estimate an effect:</strong> the graph says which variables to adjust for, and the data gives the effect. You can send the graph in the request or save it and use its <code>graph_id</code>. The result is saved only if you ask for it.</li>
<li><strong>Test a price:</strong> this takes two requests. The first works out how many units you need and assigns them; the second, once the experiment is over, compares the two prices (see <a href="#experiments">Testing a price</a>).</li>
</ul>
</section>

<section id="information"><h2>5. What data it handles</h2>
<p>The platform stores company data, what LeadMatch needs, and the causal graphs and estimates you ask it to save. Whatever you send to DynamicPricing, SmartRoute and <code>/lead-match/match</code>, and the data for testing a price or estimating an effect, is used to respond and then discarded.</p>
<div class="graph">{{INFO}}</div>
<h3>How to read the graph</h3>
<ul>
<li><strong>Company:</strong> only the key's fingerprint (<code>api_key_hash</code>) and its first characters (<code>api_key_prefix</code>), which help you recognize it, are stored.</li>
<li><strong>Invitation:</strong> who it is for, when it expires and which company used it. Only the code's fingerprint is stored.</li>
<li><strong>Dataset and CSV file:</strong> a company can have several datasets. The table describes each one, and the file lives in the company's own folder.</li>
<li><strong>Columns:</strong> the model learns from four columns. <code>lead_id</code> and <code>rep_id</code> are accepted in the file but not used for training.</li>
<li><strong>Model version and Current version:</strong> each training run adds a version, with its metrics and the dataset it used. <code>current.json</code> says which one is in use: a new version only becomes current if it is not worse (see <a href="#lead">LeadMatch</a>).</li>
</ul>
</section>

<section id="pricing"><h2>6. DynamicPricing</h2>
<p>It estimates how demand for each product changes with price and looks for the best price within your rules.</p>
<pre><code>curl -X POST http://localhost:8000/api/v1/dynamic-pricing/price \\
  -H "X-API-Key: YOUR_KEY" -H "Content-Type: application/json" \\
  -d '{
    "skus": [{
      "sku_id": "sku-1", "base_cost": 100, "current_price": 150, "stock": 50,
      "min_margin_pct": 0.15, "max_daily_variation_pct": 0.10,
      "purchase_events": [
        {"price": 140, "quantity_sold": 30}, {"price": 150, "quantity_sold": 22},
        {"price": 160, "quantity_sold": 15}, {"price": 170, "quantity_sold": 9}
      ]
    }],
    "objective": "margin"
  }'</code></pre>
<div class="table"><table>
<tr><th>Field</th><th>Meaning</th></tr>
<tr><td><code>base_cost</code>, <code>current_price</code></td><td>Unit cost and current price. Required.</td></tr>
<tr><td><code>purchase_events</code></td><td>Past sales: price and quantity. Include days without sales too, with quantity 0: they show which price is too high. It takes at least 4 events, 2 of them with sales, and 2 different prices.</td></tr>
<tr><td><code>context</code>, in each event</td><td>Optional and strongly recommended: whatever influenced both price and sales, such as <code>{"high_season": true, "promo": "2x1"}</code>. Without it, if you raise prices in high season, it looks as if raising them costs no sales. Every event carries the same variables, and each one takes 5 more events (one per category if it is text). Do not include consequences of the price, such as visits; if in doubt, check with <a href="#causal">Causal graphs</a>.</td></tr>
<tr><td><code>current_context</code></td><td>Optional: the context you want the price for. If not set, expected sales are the average of the observed contexts.</td></tr>
<tr><td><code>stock</code></td><td>Units available: no more than this is expected to sell. It must refer to the same period as <code>purchase_events</code>. Required.</td></tr>
<tr><td><code>min_margin_pct</code></td><td>Minimum profit <strong>on cost</strong>. Default: 0.15.</td></tr>
<tr><td><code>max_daily_variation_pct</code></td><td>How far the price may move from the current one. Default: 0.05.</td></tr>
<tr><td><code>competitor_price</code>, <code>max_competitor_premium_pct</code></td><td>The competitor's price and how far above it you may sell. Default: up to 0.10 more. Minimum margin and daily variation take priority.</td></tr>
<tr><td><code>objective</code></td><td><code>margin</code> seeks the highest expected profit. <code>volume</code>, the most units sold; if stock runs short, it uses the highest price that still sells everything.</td></tr>
</table></div>
<h3>How to read the response</h3>
<ul>
<li><code>recommended_price</code>: the suggested price.</li>
<li><code>elasticity</code>: how much sales change, in %, for each 1% the price goes up. <code>adjusted_for</code> lists the context taken into account.</li>
<li><code>elasticity_ci_95</code>: the range where the real elasticity may be, with 95% confidence. If it is very wide or reaches zero, there is not enough data: <code>constraints_applied</code> shows <code>estimacion_debil</code> (weak estimate), and you should <a href="#experiments">test the price</a> before applying it.</li>
<li><code>used_default_elasticity</code>: if <code>true</code>, demand could not be estimated; the reason is in <code>constraints_applied</code>. The current price is kept, adjusted only if it breaks a rule, and <code>expected_quantity</code> and <code>expected_profit</code> come back empty. The price is also kept when there is no stock.</li>
<li><code>expected_margin_on_cost_pct</code>: profit on cost; this is the one to compare with <code>min_margin_pct</code>.</li>
<li><code>expected_margin_pct</code>: profit <strong>on price</strong>. With a cost of 100 and a price of 115, the first is 15% and this one is 13%.</li>
<li><code>constraints_applied</code>: the rules applied. If they conflict, minimum margin wins, then daily variation, and the competitor last, and this field says so.</li>
</ul>
</section>

<section id="experiments"><h2>7. Testing a price</h2>
<p>Sales history can mislead: if the price went up right in high season, it looks as if raising it costs no sales. The most reliable way to find out is an experiment: assign the current price and a test price at random across stores, areas or days, and compare.</p>
<h3>Step 1: plan</h3>
<p><code>POST /api/v1/experiments/plan</code> tells you how many units you need and which price goes to each one. A unit is a store, an area or a day. It does not change your prices: you do that.</p>
<div class="table"><table>
<tr><th>Field</th><th>What it is</th></tr>
<tr><td><code>base_cost</code>, <code>current_price</code>, <code>test_price</code></td><td>Cost, current price and price to test, which must respect <code>min_margin_pct</code> (0.15 if you do not send it)</td></tr>
<tr><td><code>units</code></td><td>The units, with <code>unit_id</code> and, optionally, <code>stratum</code>: a group of similar units, such as store size or day of the week. Each group is split in half.</td></tr>
<tr><td><code>baseline_sales</code></td><td>Past sales at the current price, one per unit and covering the same length of time as in the experiment. They show how much sales vary on their own. Include the zeros.</td></tr>
<tr><td><code>detectable_change_pct</code></td><td>Optional: the smallest change in sales you want to detect; <code>-0.1</code> is a 10% drop. If you leave it out, it uses the one that keeps profit the same.</td></tr>
<tr><td><code>alpha</code>, <code>power</code></td><td>Optional: risk of seeing an effect that does not exist (0.05) and chance of detecting a real one (0.8)</td></tr>
<tr><td><code>seed</code></td><td>Optional: the same seed gives the same assignment</td></tr>
</table></div>
<ul>
<li><code>enough_units</code>: whether your units are enough. <code>required_units</code> says how many you need, and <code>achievable_change_pct</code> is the smallest change you can detect with the ones you have.</li>
<li><code>break_even_change_pct</code>: the change in sales that keeps profit the same. With a cost of 100, going from 150 to 165 pays off as long as sales drop less than 23%.</li>
<li><code>assignment</code>: the price for each unit.</li>
</ul>
<h3>Step 2: run the experiment</h3>
<p>Apply the prices exactly as assigned, without moving units between groups. Keep the request from step 1: the platform does not store it, and step 3 needs it.</p>
<h3>Step 3: analyze</h3>
<p><code>POST /api/v1/experiments/analyze</code> takes <code>plan</code> (the step 1 request, unchanged) and <code>sales</code>: the <code>unit_id</code> and sales (<code>quantity_sold</code>) of each unit. The assignment is rebuilt automatically.</p>
<ul>
<li><code>verdict</code>: <code>conviene</code> (it pays off), <code>no_conviene</code> (it does not) or <code>no_concluyente</code> (inconclusive), based on profit. Inconclusive does not mean the prices perform the same, but that there is not enough data to tell.</li>
<li><code>sales_change_pct</code> and <code>profit_change_pct</code>: how much sales and profit changed, each with its interval.</li>
<li><code>elasticity</code>: the one the experiment gives, to compare with DynamicPricing's.</li>
<li><code>missing_units</code> and <code>warnings</code>: units without data and reasons to be cautious.</li>
</ul>
<p class="note"><strong>Analyze only once, at the end.</strong> Checking partial results and stopping when they look good leads you to see effects that do not exist.</p>
</section>

<section id="route"><h2>8. SmartRoute</h2>
<p>It distributes stops among vehicles and sets the order of each trip.</p>
<pre><code>curl -X POST http://localhost:8000/api/v1/smart-route/plan-routes \\
  -H "X-API-Key: YOUR_KEY" -H "Content-Type: application/json" \\
  -d '{
    "depot": {"lat": -34.6037, "lon": -58.3816},
    "stops": [
      {"stop_id": "s1", "location": {"lat": -34.61, "lon": -58.38}, "demand": 5,
       "time_window_start_min": 0, "time_window_end_min": 240},
      {"stop_id": "s2", "location": {"lat": -34.60, "lon": -58.40}, "demand": 8,
       "time_window_start_min": 0, "time_window_end_min": 240}
    ],
    "vehicles": [{"vehicle_id": "v1", "capacity": 20}]
  }'</code></pre>
<p>Times are expressed in <strong>minutes from the start of the shift</strong>. Defaults: 5 minutes per stop, 30 km/h and a maximum of 480 minutes per route, including the return to the depot.</p>
<h3>How to read the response</h3>
<ul>
<li><code>routes</code>: for each vehicle, its stops in order, with arrival and departure, distance, duration until back at the depot, and load.</li>
<li><code>unassigned_stops</code>: the stops that did not fit in any vehicle because of capacity, schedule or duration. <strong>Always check this</strong> and handle those stops another way.</li>
</ul>
</section>

<section id="lead"><h2>9. LeadMatch</h2>
<p>It estimates how likely each lead is to buy and assigns it to the sales rep who adds the most, without exceeding anyone's capacity. It works from day one; with your history it can score based on your own results.</p>
<h3>Step 1 (optional): upload your history</h3>
<p>A <code>.csv</code>, <code>.tsv</code> or <code>.txt</code> file of up to 25 MB. CSV files from Spanish-language Excel are accepted. The columns <code>origin</code>, <code>time_on_site_minutes</code> and <code>company_size</code> describe the lead; <code>converted</code> says whether the lead bought (<code>1</code>/<code>0</code>, <code>yes</code>/<code>no</code>, <code>sí</code>/<code>no</code> or <code>true</code>/<code>false</code>).</p>
<pre><code>curl -X POST http://localhost:8000/api/v1/datasets/lead_match \\
  -H "X-API-Key: YOUR_KEY" -F "file=@leads.csv"</code></pre>
<h3>Step 2 (optional): train</h3>
<p>This takes at least 20 complete rows, with both <code>0</code> and <code>1</code> cases. Use the <code>id</code> returned by the previous step.</p>
<pre><code>curl -X POST http://localhost:8000/api/v1/lead-match/train \\
  -H "X-API-Key: YOUR_KEY" -H "Content-Type: application/json" -d '{"dataset_id": 1}'</code></pre>
<p>The response includes <code>metrics.auc</code>: 0.5 is the same as scoring at random, and the closer to 1, the better.</p>
<p><strong>Training does not always change the model in use.</strong> The new version is saved, but it only becomes current if its AUC reaches 0.55 and it is no worse than the current model measured on the same rows. Check <code>promoted</code> and <code>promotion_reason</code> in the response.</p>
<h3>Step 3: assign</h3>
<pre><code>curl -X POST http://localhost:8000/api/v1/lead-match/match \\
  -H "X-API-Key: YOUR_KEY" -H "Content-Type: application/json" \\
  -d '{
    "leads": [{"lead_id": "l1", "origin": "paid_ads", "time_on_site_minutes": 22, "company_size": 300}],
    "reps": [{"rep_id": "r1", "capacity": 2}, {"rep_id": "r2", "capacity": 3, "specialties": ["paid_ads"]}]
  }'</code></pre>
<p>For each rep you can set <code>historical_close_rate</code> (default: 0.5) and <code>specialties</code>, which multiply the score by <code>specialty_bonus</code> (default: 1.2).</p>
<h3>How to read the response</h3>
<ul>
<li><code>assignments</code>: lead, sales rep, purchase probability and score.</li>
<li><code>unmatched_leads</code>: leads with no rep because of insufficient capacity.</li>
<li><code>used_default_scoring</code>: <code>true</code> means the fallback formula was used instead of your own model.</li>
</ul>
<h3>View versions and return to an earlier one</h3>
<p>To list the versions, with their metrics and which one is current:</p>
<pre><code>curl http://localhost:8000/api/v1/lead-match/models -H "X-API-Key: YOUR_KEY"</code></pre>
<p>To make a version current, whether an earlier one or one that training did not promote:</p>
<pre><code>curl -X POST http://localhost:8000/api/v1/lead-match/models/{version_id}/promote -H "X-API-Key: YOUR_KEY"</code></pre>
<p>The last 20 versions are kept. Older ones are deleted when training, except the current one.</p>
</section>

<section id="causal"><h2>10. Causal graphs</h2>
<p>Use them to find out, before measuring an effect, whether your data is enough and which variables to adjust for. For example: if you raise prices in high season and also sell more, comparing prices and sales without accounting for the season gives a misleading result.</p>
<p>You describe which variable influences which. At this step the API receives no data and does not calculate the effect: it only reviews the graph.</p>
<h3>Check the graph</h3>
<p><code>POST /api/v1/causal/dag/validate</code> takes <code>nodes</code> (variables) and <code>edges</code> (arrows from cause to effect). It reports every problem at once: cycles, repetitions and undeclared variables. Mark variables that matter but you cannot measure with <code>"observed": false</code>: declaring them is what makes it possible to detect missing data. Messages and problem codes are in Spanish.</p>
<h3>Find out which variables to adjust for</h3>
<pre><code>curl -X POST http://localhost:8000/api/v1/causal/dag/identify \\
  -H "X-API-Key: YOUR_KEY" -H "Content-Type: application/json" \\
  -d '{
    "dag": {
      "nodes": [{"name": "season"}, {"name": "price"}, {"name": "visits"}, {"name": "sales"}],
      "edges": [
        {"source": "season", "target": "price"}, {"source": "season", "target": "sales"},
        {"source": "price", "target": "visits"}, {"source": "visits", "target": "sales"}
      ]
    },
    "treatment": "price", "outcome": "sales", "proposed_adjustment": ["visits"]
  }'</code></pre>
<p>In this example you need to adjust for <code>season</code>, and the proposal to adjust for <code>visits</code> is rejected, because visits are part of the effect of price.</p>
<h3>How to read the response</h3>
<ul>
<li><code>identifiable_by_backdoor</code>: <code>true</code> if adjusting for variables you can measure is enough. <code>false</code> does not rule out other methods, such as an experiment.</li>
<li><code>adjustment_set</code>: the variables to adjust for. An empty list means no adjustment is needed; other sets may be equally valid.</li>
<li><code>open_path</code>: if it is not possible, the confounding path that stays open.</li>
<li><code>not_adjustable</code>: consequences of the treatment, which you should not adjust for.</li>
<li><code>proposed_adjustment</code>: if you sent a proposal, says whether it is valid and what is missing or should not be there.</li>
</ul>
<h3>Save a graph</h3>
<p>This way you do not need to send it in full every time. Save it under a name and then use <code>"graph_id"</code> instead of <code>"dag"</code>, both in <code>/causal/dag/identify</code> and in <code>/causal/effects</code>.</p>
<div class="table"><table>
<tr><th>Action</th><th>Route</th><th>Details</th></tr>
<tr><td>Save</td><td><code>POST /api/v1/causal/graphs</code></td><td>Takes <code>name</code> and <code>dag</code>. If the name already exists, it creates the next version; earlier ones do not change.</td></tr>
<tr><td>List</td><td><code>GET /api/v1/causal/graphs</code></td><td>Every version, with its <code>id</code>.</td></tr>
<tr><td>View</td><td><code>GET /api/v1/causal/graphs/{id}</code></td><td>The full graph.</td></tr>
<tr><td>Delete</td><td><code>DELETE /api/v1/causal/graphs/{id}</code></td><td>Deletes one version, permanently. If a saved estimate uses it, returns 409.</td></tr>
</table></div>
<div class="note"><strong>The answer is only as good as the graph.</strong> The API cannot know whether you forgot a cause: it only works with what you declare.</div>
</section>

<section id="effects"><h2>11. Estimating an effect</h2>
<p><code>POST /api/v1/causal/effects</code> tells you how much an outcome changes because of an action that was or was not taken (for example, a discount), leaving out what other causes explain. It uses the graph to decide which variables to adjust for.</p>
<p><a href="/docs">/docs</a> has a sample request ready to try: 240 simulated days in which a discount adds 5 sales. The simple comparison gives 8.9, because high season has more discounts and also more sales; the adjusted estimate gives about 5.</p>
<h3>What to send</h3>
<div class="table"><table>
<tr><th>Field</th><th>Meaning</th></tr>
<tr><td><code>dag</code>, <code>treatment</code>, <code>outcome</code></td><td>The graph, the action and the outcome, as in <code>/causal/dag/identify</code>. Instead of <code>dag</code> you can send <code>graph_id</code>.</td></tr>
<tr><td><code>data</code></td><td>One list per variable, all the same length. The action is 0 or 1. Text is treated as categories.</td></tr>
<tr><td><code>adjustment_set</code></td><td>Optional: which variables to adjust for. It must be valid according to the graph.</td></tr>
<tr><td><code>negative_control_outcome</code></td><td>Optional and strongly recommended: something the action could not change, such as last month's sales. If an effect shows up there, a cause is missing.</td></tr>
<tr><td><code>save</code>, <code>label</code></td><td>Optional: <code>"save": true</code> saves the estimate and <code>label</code> gives it a name.</td></tr>
</table></div>
<h3>How to read the response</h3>
<ul>
<li><code>ate</code> and <code>ci_95</code>: the average effect and its confidence interval. If the interval includes zero, the data is not enough to claim an effect.</li>
<li><code>unadjusted_difference</code>: the simple comparison between groups, to see how much the adjustment changed.</li>
<li><code>overlap</code>: whether the two groups are comparable. If they are not, the API returns 422 instead of a number.</li>
<li><code>balance</code>: how similar the groups are after adjusting. Below 0.1 is preferable.</li>
<li><code>placebo</code>: the effect of a made-up action, which should be zero. It checks the calculation, not omitted causes.</li>
<li><code>e_value</code>: how strong an omitted cause would have to be to explain the whole effect. Close to 1, a very weak one is enough.</li>
<li><code>warnings</code>: what to review before using the result.</li>
</ul>
<h3>Save the estimate</h3>
<p>With <code>"save": true</code>, the response includes a <code>run_id</code>. The graph, the parameters and the result are saved, so you can review later how a number was reached.</p>
<div class="table"><table>
<tr><th>Action</th><th>Route</th><th>Details</th></tr>
<tr><td>List</td><td><code>GET /api/v1/causal/runs</code></td><td>Effect, interval and number of warnings for each one.</td></tr>
<tr><td>View</td><td><code>GET /api/v1/causal/runs/{id}</code></td><td>The request without the data, in <code>request</code>, and the full response, in <code>result</code>.</td></tr>
<tr><td>Delete</td><td><code>DELETE /api/v1/causal/runs/{id}</code></td><td>Permanent.</td></tr>
</table></div>
<p><strong>The data is not saved</strong>, only a fingerprint: <code>data_fingerprint</code>. To repeat an estimate, send <code>request</code> again with the same data; if the fingerprint and <code>method_version</code> match, the result is the same. Names of variables and of their categories are saved: do not use personal data as categories.</p>
<div class="note"><strong>No check can reliably detect a cause you did not declare.</strong> For an important decision, an experiment with random assignment is more reliable.</div>
</section>

<section id="datasets"><h2>12. Managing datasets</h2>
<div class="table"><table>
<tr><th>Action</th><th>Route</th><th>Details</th></tr>
<tr><td>Upload</td><td><code>POST /api/v1/datasets/lead_match</code></td><td>A file identical to one already uploaded is not duplicated.</td></tr>
<tr><td>List</td><td><code>GET /api/v1/datasets/lead_match</code></td><td><code>is_active</code> marks the current one.</td></tr>
<tr><td>View first rows</td><td><code>GET /api/v1/datasets/lead_match/{id}/preview</code></td><td>Shows up to 20 rows.</td></tr>
<tr><td>Replace</td><td><code>PUT /api/v1/datasets/lead_match/{id}</code></td><td>Corrects the content and keeps the same <code>id</code>.</td></tr>
<tr><td>Mark as current</td><td><code>POST /api/v1/datasets/lead_match/{id}/activate</code></td><td>For information only: training always takes a <code>dataset_id</code>.</td></tr>
<tr><td>Delete</td><td><code>DELETE /api/v1/datasets/lead_match/{id}</code></td><td>Deletes the file and the record, permanently. Models already trained are not affected.</td></tr>
</table></div>
<p>Each company can have up to 50 datasets and 500 MB in total. When you reach the limit, delete the ones you no longer use or replace an existing one.</p>
</section>

<section id="limits"><h2>13. Limits and errors</h2>
<div class="table"><table>
<tr><th>Limit</th><th>Value</th></tr>
<tr><td>Requests per company</td><td>120 per minute; <code>/train</code>, 5; uploading or replacing datasets, 10</td></tr>
<tr><td>Requests per IP</td><td>600 per minute. <code>/health</code> does not count, so a monitor can poll it often</td></tr>
<tr><td>Sign-ups and key changes per IP</td><td>10 per hour each</td></tr>
<tr><td>Size</td><td>25 MB per file and 10 MB per JSON request</td></tr>
<tr><td>DynamicPricing</td><td>500 products and 5,000 sales per product; 10 context variables; prices and costs between 0.0001 and 1,000,000,000; up to 1,000,000,000 units in stock or sales</td></tr>
<tr><td>Testing a price</td><td>From 20 to 5,000 units; 50 groups; at least 14 past sales figures; prices that differ by 1% or more</td></tr>
<tr><td>SmartRoute</td><td>100 stops and 100 vehicles; times up to 10,000,000 minutes</td></tr>
<tr><td>Causal graphs</td><td>50 variables and 500 arrows; 200 saved versions per company</td></tr>
<tr><td>Estimating an effect</td><td>From 50 observations per group to 50,000 in total; 10 from the smaller group per adjustment variable; 20 categories per variable; 10 requests per minute; 500 saved estimates per company</td></tr>
<tr><td>LeadMatch</td><td>1,000 leads, 200 sales reps and 2,000,000 lead-by-slot combinations; up to 100 <code>specialties</code> per rep, 100 characters each; <code>time_on_site_minutes</code> up to 10,080 (one week) and <code>company_size</code> up to 10,000,000, also in the training history</td></tr>
</table></div>
<div class="table"><table>
<tr><th>Code</th><th>What happened</th><th>What to do</th></tr>
<tr><td>400</td><td>The file is invalid or does not look like a leads dataset</td><td>Check the format and columns</td></tr>
<tr><td>401</td><td>The key is missing or invalid</td><td>Check the <code>X-API-Key</code> header</td></tr>
<tr><td>403</td><td>Sign-up requires an invitation, and the code is missing, wrong, expired or already used</td><td>Ask the platform administrator for one</td></tr>
<tr><td>404</td><td>The dataset, graph or estimate does not exist or belongs to another company</td><td>Check the <code>id</code></td></tr>
<tr><td>409</td><td>The email is already registered, a storage limit was reached, a dataset's file is no longer on the server, or the graph you want to delete is in use</td><td>Use the existing key, delete what you no longer use, or upload the file again with <code>PUT</code></td></tr>
<tr><td>413</td><td>The file or request is too large</td><td>Reduce or split it</td></tr>
<tr><td>422</td><td>Data is missing, badly formatted (for example, <code>Infinity</code> or <code>NaN</code> in a number), or the request exceeds a cap</td><td>The response detail names the field or column</td></tr>
<tr><td>429</td><td>A request limit was exceeded</td><td>Wait and retry</td></tr>
</table></div>
</section>

<section id="limitations"><h2>14. Current limitations</h2>
<p>These are worth knowing before you use the results in a real decision.</p>
<h3>DynamicPricing</h3>
<ul>
<li>It only accounts for seasonality, promotions or other causes if you send them in <code>context</code>. <strong>Without context, the recommendation can end up far above the best price.</strong></li>
<li>It assumes context changes the level of sales, but not how much price matters. With few events or very variable sales the estimate is weak: check <code>elasticity_ci_95</code>. That margin does not cover anything missing from <code>context</code>.</li>
<li>The competitor only acts as a ceiling: it does not push the price down if you are already below that limit.</li>
</ul>
<h3>Testing a price</h3>
<ul>
<li>It compares one product and two prices at a time, and measures only that product: if its customers switch to another of yours, it does not see it.</li>
<li>It assumes one unit does not affect another. That fails if people wait for the cheap day or go to the cheaper store; in that case, use distant areas or whole weeks.</li>
<li>The size is an approximation based on your past sales. With groups it tends to ask for more units than needed, because it does not discount the difference between them.</li>
<li>It cannot detect whether the prices were applied as the plan said.</li>
</ul>
<h3>SmartRoute</h3>
<ul>
<li>It calculates in straight lines at constant speed, with no streets or traffic: <strong>real times will be longer</strong>, so leave some slack in your time windows.</li>
<li>It looks for a good solution, not necessarily the best possible one. A stop listed as unassigned might fit with a different distribution of routes.</li>
<li>All routes leave the depot at the start of the shift, and there is a single depot.</li>
</ul>
<h3>LeadMatch</h3>
<ul>
<li>The model uses only three lead attributes: origin, time on site and company size. It does not learn from each rep's history: you supply the close rate and specialties.</li>
<li>Promoting a version does not prove it will work well on future leads: AUC is measured on historical data.</li>
</ul>
<h3>Account</h3>
<ul>
<li>Sign-up does not verify the email. The 409 error reveals whether an email is already registered; with sign-up by invitation, only to someone holding a valid code. The email is case-insensitive: it is stored in lowercase.</li>
<li>The model history keeps the last 20 versions per company, and dataset storage is limited to 50 files and 500 MB per company.</li>
</ul>
<h3>Causal graphs and effects</h3>
<ul>
<li>Only back-door adjustment is searched, for the total effect of a yes-or-no action. They do not yet work for gradual actions, such as different price levels.</li>
<li>The models capture straight relationships, simple curves, bends and combinations of two variables, depending on sample size. A very steep relationship or one with extreme values can bias the result without a warning.</li>
<li>The interval assumes independent observations. With many rows from the same customer or product, it comes out narrower than it should.</li>
<li>Data is never stored: to repeat an estimate you need to keep it yourself.</li>
<li>DynamicPricing and LeadMatch do not read these graphs or estimates: you choose the context for prices.</li>
</ul>
</section>

<section id="install"><h2>15. Installation</h2>
<p>For whoever installs the platform. Requires Python 3.11.</p>
<pre><code>pip install -r requirements.txt
cp .env.example .env
python migrar.py
uvicorn app.main:app</code></pre>
<ul>
<li><strong>Existing database:</strong> back it up and run <code>python migrar.py</code> before starting the new version; the Docker image does this by itself. Keys already issued keep working, but that migration cannot be reverted. If two companies share an email (case-insensitive), the migration stops without changes and lists the duplicates.</li>
<li><strong>Production:</strong> with <code>ENV=production</code>, which the Docker image already sets, the API does not start without PostgreSQL or a writable <code>storage/</code> folder. <code>/health</code> returns 503 if the database does not answer.</li>
<li><strong>Company sign-up:</strong> in production it is by invitation. Create a code for each company with <code>python invitar.py "Name"</code>; it is shown only once and expires after 30 days (<code>--dias</code> changes that). <code>--listar</code> lists the invitations and <code>--anular ID</code> deletes an unused one. In development sign-up is open; <code>OPEN_REGISTRATION</code> (<code>true</code> or <code>false</code>) changes it in either case.</li>
<li><strong>Behind a proxy or PaaS:</strong> set <code>CLIENT_IP_HEADER</code> or <code>TRUSTED_PROXY_HOPS</code> (see <code>.env.example</code>). Otherwise, all clients share the per-IP limits.</li>
<li><strong>Files:</strong> datasets and models are stored in <code>storage/</code>. On a PaaS, mount a persistent volume there or they will be lost on redeploy.</li>
<li><strong>Quotas:</strong> <code>MAX_DATASETS_PER_COMPANY</code>, <code>MAX_DATASET_STORAGE_BYTES_PER_COMPANY</code> and <code>MAX_MODEL_VERSIONS</code> change the per-company limits.</li>
<li><strong>Multiple instances:</strong> limit counters live in each process's memory. Sharing them requires common storage such as Redis.</li>
</ul>
</section>
"""

PAGES = {
    "es": {
        "file": "manual.html",
        "title": "Manual de la plataforma",
        "heading": "Manual de uso",
        "subtitle": "Plataforma B2B de optimización: DynamicPricing, SmartRoute y LeadMatch",
        "switch_href": "/manual/en",
        "switch_label": "English",
        "footer": 'Referencia técnica de la API: <a href="/docs">/docs</a>.',
        "body": BODY_ES,
    },
    "en": {
        "file": "manual_en.html",
        "title": "Platform manual",
        "heading": "User manual",
        "subtitle": "B2B optimization platform: DynamicPricing, SmartRoute and LeadMatch",
        "switch_href": "/manual",
        "switch_label": "Español",
        "footer": 'Technical API reference: <a href="/docs">/docs</a>.',
        "body": BODY_EN,
    },
}


def render(lang: str) -> str:
    page = PAGES[lang]
    body = (
        page["body"]
        .replace("{{FLOW}}", flow_graph(lang))
        .replace("{{INFO}}", info_graph(lang))
        .replace("{{LEGEND}}", legend(lang))
    )
    return (
        f'<!doctype html>\n<html lang="{lang}">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{page['title']}</title>\n<style>{CSS}</style>\n</head>\n<body>\n"
        f'<header><div class="wrap"><div><h1>{page["heading"]}</h1><p>{page["subtitle"]}</p></div>'
        f'<a class="lang" href="{page["switch_href"]}">{page["switch_label"]}</a></div></header>\n'
        f'<main class="wrap">{body}</main>\n'
        f'<div class="wrap"><footer>{page["footer"]}</footer></div>\n</body>\n</html>\n'
    )


def main() -> None:
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    for lang, page in PAGES.items():
        (STATIC_DIR / page["file"]).write_text(render(lang), encoding="utf-8", newline="\n")
        print(f"Generado: {STATIC_DIR / page['file']}")


if __name__ == "__main__":
    main()
