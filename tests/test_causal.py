"""Grafos causales: validación del DAG e identificación por puerta trasera.

Además de casos de libro, la identificación se compara con una implementación por fuerza
bruta que no usa networkx: enumera todos los caminos y todos los conjuntos posibles."""

import itertools
import random

import networkx as nx
import pytest

from app.cases.causal import graph as g
from app.cases.causal.schemas import MAX_EDGES, MAX_NODES, IdentifyRequest
from app.cases.causal.service import identify

VALIDATE = "/api/v1/causal/dag/validate"
IDENTIFY = "/api/v1/causal/dag/identify"


def _dag(edges: str, hidden: str = "", isolated: str = "") -> dict:
    """ "a>b b>c" -> el grafo con esas flechas; `hidden` son las variables no observadas."""
    pairs = [tuple(e.split(">")) for e in edges.split()]
    names = dict.fromkeys([n for pair in pairs for n in pair] + isolated.split())
    return {
        "nodes": [{"name": n, "observed": n not in hidden.split()} for n in names],
        "edges": [{"source": a, "target": b} for a, b in pairs],
    }


def _identify(edges: str, hidden: str = "", proposed: list[str] | None = None, isolated: str = ""):
    return identify(
        IdentifyRequest(
            dag=_dag(edges, hidden, isolated), treatment="t", outcome="y", proposed_adjustment=proposed
        )
    )


@pytest.fixture()
def headers(company_api_key):
    return {"X-API-Key": company_api_key}


# ---------------------------------------- GRA-01: validación


def test_dag_valido_devuelve_el_orden_de_causas_a_efectos(client, headers):
    resp = client.post(VALIDATE, headers=headers, json=_dag("z>t z>y t>y"))
    assert resp.status_code == 200
    assert resp.json() == {"valid": True, "problems": [], "topological_order": ["z", "t", "y"]}


@pytest.mark.parametrize(
    ("dag", "code", "nodes"),
    [
        (_dag("a>b b>c c>a"), "ciclo", {"a", "b", "c"}),
        (_dag("a>a"), "autolazo", {"a"}),
        (_dag("a>b a>b"), "arista_repetida", {"a", "b"}),
        ({"nodes": [{"name": "a"}], "edges": [{"source": "a", "target": "b"}]}, "nodo_sin_declarar", {"b"}),
        ({"nodes": [{"name": "a"}, {"name": " a "}], "edges": []}, "nodo_repetido", {"a"}),
    ],
)
def test_cada_problema_se_informa_con_sus_nodos(client, headers, dag, code, nodes):
    body = client.post(VALIDATE, headers=headers, json=dag).json()
    assert body["valid"] is False
    assert body["topological_order"] is None
    assert [(p["code"], set(p["nodes"])) for p in body["problems"]] == [(code, nodes)]


def test_se_informan_todos_los_problemas_juntos(client, headers):
    dag = _dag("a>b b>a c>c")
    dag["edges"].append({"source": "a", "target": "x"})
    body = client.post(VALIDATE, headers=headers, json=dag).json()
    assert {p["code"] for p in body["problems"]} == {"ciclo", "autolazo", "nodo_sin_declarar"}


@pytest.mark.parametrize(
    "dag",
    [
        {"nodes": [], "edges": []},
        {"nodes": [{"name": "  "}], "edges": []},
        {"nodes": [{"name": "x" * 65}], "edges": []},
        {"nodes": [{"name": f"n{i}"} for i in range(MAX_NODES + 1)], "edges": []},
        {"nodes": [{"name": "a"}], "edges": [{"source": "a", "target": "b"}] * (MAX_EDGES + 1)},
    ],
)
def test_fuera_de_los_topes_da_422(client, headers, dag):
    assert client.post(VALIDATE, headers=headers, json=dag).status_code == 422


@pytest.mark.parametrize("path", [VALIDATE, IDENTIFY])
def test_requieren_api_key(client, path):
    assert client.post(path, json={}).status_code == 401


# ---------------------------------------- GRA-02: identificación


@pytest.mark.parametrize(
    ("edges", "expected"),
    [
        ("t>y", []),  # sin confusión
        ("z>t z>y t>y", ["z"]),  # confusor
        ("z>t z>y w>t w>y t>y", ["w", "z"]),  # dos confusores
        ("t>m m>y", []),  # el mediador no se ajusta
        ("t>c y>c t>y", []),  # colisionador: el camino ya está bloqueado
        ("a>t a>m b>m b>y t>y", []),  # sesgo M: ajustar por m lo crearía
    ],
)
def test_conjunto_de_ajuste_en_casos_de_libro(edges, expected):
    result = _identify(edges)
    assert result.identifiable_by_backdoor is True
    assert result.adjustment_set == expected
    assert result.open_path is None


def test_confusor_no_observado_no_es_identificable_y_muestra_el_camino():
    result = _identify("u>t u>y t>y", hidden="u")
    assert result.identifiable_by_backdoor is False
    assert result.adjustment_set is None
    assert result.open_path == "t <- u -> y"
    assert "experimento" in result.explanation


def test_un_confusor_no_observado_se_puede_bloquear_por_otra_variable():
    assert _identify("u>z z>t u>y t>y", hidden="u").adjustment_set == ["z"]


def test_resultado_que_causa_al_tratamiento():
    result = _identify("y>t")
    assert result.identifiable_by_backdoor is False
    assert "sentido contrario" in result.explanation
    assert result.has_causal_path is False


def test_sin_camino_causal_el_grafo_supone_que_no_hay_efecto():
    result = _identify("z>t z>y")
    assert result.adjustment_set == ["z"]
    assert result.has_causal_path is False
    assert "no hay efecto" in result.explanation


def test_mediadores_y_descendientes_no_se_ajustan():
    result = _identify("t>m m>y t>d")
    assert {(n.name, n.code) for n in result.not_adjustable} == {("m", "mediador"), ("d", "descendiente")}


@pytest.mark.parametrize(
    ("edges", "proposed", "valid", "text"),
    [
        ("z>t z>y t>y", ["z"], True, None),
        ("z>t z>y w>t t>y", ["z", "w"], True, None),  # de más, pero válido
        ("z>t z>y t>y", [], False, "t <- z -> y"),
        ("t>m m>y", ["m"], False, "a través de m"),
        ("t>c y>c t>y", ["c"], False, "consecuencia de t"),
        ("a>t a>m b>m b>y t>y", ["m"], False, "t <- a -> m <- b -> y"),  # abre el colisionador
        ("a>t a>m b>m b>y t>y", ["m", "a"], True, None),
        ("t>y", ["x"], False, "no está en el grafo"),
        ("t>y", ["y"], False, "es el tratamiento o el resultado"),
    ],
)
def test_revision_de_un_ajuste_propuesto(edges, proposed, valid, text):
    review = _identify(edges, proposed=proposed).proposed_adjustment
    assert review.valid is valid
    if text:
        assert any(text in problem for problem in review.problems), review.problems


def test_proponer_una_variable_no_observada():
    review = _identify("u>t u>y t>y", hidden="u", proposed=["u"]).proposed_adjustment
    assert review.valid is False
    assert any("no observada" in p for p in review.problems)
    assert review.open_path == "t <- u -> y"


def test_sin_propuesta_no_hay_revision():
    assert _identify("t>y").proposed_adjustment is None


@pytest.mark.parametrize(
    ("changes", "text"),
    [
        ({"dag": _dag("t>y y>t")}, "ciclo"),
        ({"treatment": "otra"}, "no está en el grafo"),
        ({"treatment": "u"}, "no observada"),
        ({"treatment": "y"}, "distintas"),
    ],
)
def test_pedidos_que_no_se_pueden_identificar_dan_422(client, headers, changes, text):
    payload = {"dag": _dag("u>t u>y t>y", hidden="u"), "treatment": "t", "outcome": "y", **changes}
    resp = client.post(IDENTIFY, headers=headers, json=payload)
    assert resp.status_code == 422
    assert text in resp.json()["detail"]


def test_los_ejemplos_de_docs_funcionan(client, headers):
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    valid = client.post(VALIDATE, headers=headers, json=schemas["DagValidateRequest"]["examples"][0])
    assert valid.json()["valid"] is True
    body = client.post(IDENTIFY, headers=headers, json=schemas["IdentifyRequest"]["examples"][0]).json()
    assert body["adjustment_set"] == ["estacion", "promocion"]
    assert body["proposed_adjustment"]["valid"] is False


# ---------------------------------------- Contra fuerza bruta


def _descendants(edges: set, node: str) -> set[str]:
    found, pending = set(), [node]
    while pending:
        current = pending.pop()
        for a, b in edges:
            if a == current and b not in found:
                found.add(b)
                pending.append(b)
    return found


def _blocks_confusion(nodes: list, edges: set, adjusted: set) -> bool:
    """Definición de libro: cada camino entre t e y que empieza con una flecha hacia t tiene un
    colisionador sin ajustar (ni él ni sus descendientes) u otra variable ajustada."""

    def paths(path):
        if path[-1] == "y":
            yield path
            return
        for n in nodes:
            if n not in path and ((path[-1], n) in edges or (n, path[-1]) in edges):
                yield from paths([*path, n])

    for path in paths(["t"]):
        if (path[1], "t") not in edges:
            continue
        blocked = False
        for before, node, after in zip(path, path[1:], path[2:], strict=False):
            if (before, node) in edges and (after, node) in edges:
                blocked |= not ({node} | _descendants(edges, node)) & adjusted
            else:
                blocked |= node in adjusted
        if not blocked:
            return False
    return True


@pytest.mark.parametrize("seed", range(300))
def test_coincide_con_fuerza_bruta(seed):
    rng = random.Random(seed)
    others = list("abcde")[: rng.randint(1, 5)]
    order = rng.sample(["t", "y", *others], len(others) + 2)
    edges = {(a, b) for a, b in itertools.combinations(order, 2) if rng.random() < 0.45}
    observed = {"t", "y"} | {n for n in others if rng.random() < 0.75}

    graph = nx.DiGraph()
    graph.add_nodes_from(order)
    graph.add_edges_from(edges)
    allowed = sorted(observed - _descendants(edges, "t") - {"t", "y"})
    valid_sets = [
        set(s)
        for size in range(len(allowed) + 1)
        for s in itertools.combinations(allowed, size)
        if _blocks_confusion(order, edges, set(s))
    ]

    found = g.minimal_adjustment_set(graph, "t", "y", observed)

    if found is None:
        assert valid_sets == []
        widest = g.widest_adjustment(graph, "t", "y", observed)
        assert g.open_backdoor_path(graph, "t", "y", widest) is not None
    else:
        assert set(found) in valid_sets
        assert not any(s < set(found) for s in valid_sets), "sobra alguna variable"

    for size in range(len(allowed) + 1):
        for subset in map(set, itertools.combinations(allowed, size)):
            assert (g.open_backdoor_path(graph, "t", "y", subset) is None) == (subset in valid_sets)
