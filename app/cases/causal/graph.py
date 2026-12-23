"""
Validación de grafos causales (DAG) e identificación por el criterio de puerta trasera
(Pearl). Un conjunto Z sirve para medir el efecto total del tratamiento T sobre el
resultado Y si:

  1. ninguna variable de Z es consecuencia de T; y
  2. Z bloquea todos los caminos entre T e Y que empiezan con una flecha hacia T. Es lo
     mismo que pedir que Z separe a T de Y en el grafo sin las flechas que salen de T.

La separación y el conjunto mínimo los resuelve networkx. `open_backdoor_path` es propio:
devuelve además CUÁL es el camino que queda abierto, para poder explicarlo.
"""

from collections import deque

import networkx as nx

from app.cases.causal.schemas import CausalDag, DagProblem


def _repeated(items: list) -> list:
    return sorted({item for item in items if items.count(item) > 1})


def find_problems(dag: CausalDag) -> list[DagProblem]:
    """Todo lo que impide usar el grafo. Lista vacía: es un DAG bien declarado."""
    names = [n.name for n in dag.nodes]
    pairs = [(e.source, e.target) for e in dag.edges]

    problems = [
        DagProblem(code="nodo_repetido", message=f"El nodo '{name}' está declarado más de una vez.", nodes=[name])
        for name in _repeated(names)
    ]
    problems += [
        DagProblem(code="arista_repetida", message=f"La flecha {a} -> {b} está repetida.", nodes=[a, b])
        for a, b in _repeated(pairs)
    ]
    problems += [
        DagProblem(
            code="nodo_sin_declarar",
            message=f"'{name}' aparece en una flecha pero no en la lista de nodos.",
            nodes=[name],
        )
        for name in sorted({name for pair in pairs for name in pair} - set(names))
    ]
    problems += [
        DagProblem(code="autolazo", message=f"'{a}' no puede causarse a sí mismo.", nodes=[a])
        for a in sorted({a for a, b in pairs if a == b})
    ]

    graph = nx.DiGraph([(a, b) for a, b in pairs if a != b])
    try:
        cycle = [a for a, _b in nx.find_cycle(graph)]
    except nx.NetworkXNoCycle:
        return problems
    message = f"Hay un ciclo: {' -> '.join([*cycle, cycle[0]])}. Una variable no puede ser causa y efecto de otra."
    return [*problems, DagProblem(code="ciclo", message=message, nodes=cycle)]


def build_graph(dag: CausalDag) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(n.name for n in dag.nodes)
    graph.add_edges_from((e.source, e.target) for e in dag.edges)
    return graph


def topological_order(graph: nx.DiGraph) -> list[str]:
    return list(nx.lexicographical_topological_sort(graph))


def _without_treatment_effects(graph: nx.DiGraph, treatment: str) -> nx.DiGraph:
    backdoor = graph.copy()
    backdoor.remove_edges_from(list(graph.out_edges(treatment)))
    return backdoor


def allowed_adjustments(graph: nx.DiGraph, treatment: str, outcome: str, observed: set[str]) -> set[str]:
    return observed - nx.descendants(graph, treatment) - {treatment, outcome}


def minimal_adjustment_set(
    graph: nx.DiGraph, treatment: str, outcome: str, observed: set[str]
) -> list[str] | None:
    """Un conjunto válido del que no sobra ninguna variable, o None si no existe."""
    found = nx.find_minimal_d_separator(
        _without_treatment_effects(graph, treatment),
        treatment,
        outcome,
        restricted=allowed_adjustments(graph, treatment, outcome, observed),
    )
    return None if found is None else sorted(found)


def widest_adjustment(graph: nx.DiGraph, treatment: str, outcome: str, observed: set[str]) -> set[str]:
    """Las variables permitidas que son causa de T o de Y. Si este conjunto no bloquea la
    confusión, ningún otro lo hace: sirve para mostrar un camino imposible de cerrar."""
    causes = nx.ancestors(graph, treatment) | nx.ancestors(graph, outcome)
    return causes & allowed_adjustments(graph, treatment, outcome, observed)


def open_backdoor_path(graph: nx.DiGraph, treatment: str, outcome: str, adjusted: set[str]) -> str | None:
    """El camino de confusión más corto que queda abierto al ajustar por `adjusted`, escrito
    como `precio <- estacion -> ventas`, o None si están todos bloqueados.

    Recorre estados (variable, si se llegó por una flecha que entra en ella). Una variable
    ajustada corta el paso, salvo que sea un colisionador (dos flechas que entran): ahí es
    al revés, y ajustar por ella o por una consecuencia suya abre el camino."""
    backdoor = _without_treatment_effects(graph, treatment)
    opens_collider = set(adjusted).union(*(nx.ancestors(backdoor, z) for z in adjusted))

    start = (treatment, False)
    previous: dict[tuple[str, bool], tuple[str, bool] | None] = {start: None}
    queue = deque([start])
    while queue:
        state = queue.popleft()
        node, arrow_into_node = state
        if node == outcome:
            return _describe_path(backdoor, state, previous)

        steps: list[tuple[str, bool]] = []
        if node not in adjusted:
            steps += [(child, True) for child in sorted(backdoor.successors(node))]
        if (node in opens_collider) if arrow_into_node else (node not in adjusted):
            steps += [(parent, False) for parent in sorted(backdoor.predecessors(node))]
        for step in steps:
            if step not in previous:
                previous[step] = state
                queue.append(step)
    return None


def _describe_path(graph: nx.DiGraph, last: tuple[str, bool], previous: dict) -> str:
    states = [last]
    while previous[states[-1]] is not None:
        states.append(previous[states[-1]])
    states.reverse()
    text = states[0][0]
    for node, arrow_into_node in states[1:]:
        text += f" {'->' if arrow_into_node else '<-'} {node}"
    return text
