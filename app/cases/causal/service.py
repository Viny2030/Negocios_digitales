"""Orquesta los grafos causales: valida el DAG, busca el ajuste y arma las explicaciones."""

import networkx as nx

from app.cases.causal import graph as g
from app.cases.causal.schemas import (
    DagValidateRequest,
    DagValidateResponse,
    IdentifyRequest,
    IdentifyResponse,
    NotAdjustable,
    ProposedAdjustmentReview,
)


class InvalidDagError(ValueError):
    """El grafo no es válido, o el tratamiento y el resultado no se pueden usar con él."""


def validate_dag(request: DagValidateRequest) -> DagValidateResponse:
    problems = g.find_problems(request)
    order = None if problems else g.topological_order(g.build_graph(request))
    return DagValidateResponse(valid=not problems, problems=problems, topological_order=order)


def _check_request(request: IdentifyRequest) -> None:
    if problems := g.find_problems(request.dag):
        raise InvalidDagError("El grafo no es válido. " + " ".join(p.message for p in problems))

    observed = {n.name: n.observed for n in request.dag.nodes}
    for role, name in (("treatment", request.treatment), ("outcome", request.outcome)):
        if name not in observed:
            raise InvalidDagError(f"{role}: '{name}' no está en el grafo.")
        if not observed[name]:
            raise InvalidDagError(f"{role}: '{name}' está marcada como no observada, y hace falta tener el dato.")
    if request.treatment == request.outcome:
        raise InvalidDagError("treatment y outcome tienen que ser variables distintas.")


def _not_adjustable(graph: nx.DiGraph, treatment: str, outcome: str) -> list[NotAdjustable]:
    result = []
    for name in sorted(nx.descendants(graph, treatment) - {outcome}):
        if nx.has_path(graph, name, outcome):
            code, message = "mediador", f"{treatment} actúa sobre {outcome} a través de {name}."
        else:
            code, message = "descendiente", f"{name} es una consecuencia de {treatment}."
        result.append(NotAdjustable(name=name, code=code, message=message))
    return result


def _review_proposal(
    graph: nx.DiGraph, request: IdentifyRequest, observed: set[str], forbidden: list[NotAdjustable]
) -> ProposedAdjustmentReview | None:
    if request.proposed_adjustment is None:
        return None

    proposed = set(request.proposed_adjustment)
    messages = {n.name: n.message for n in forbidden}
    problems = []
    for name in sorted(proposed):
        if name not in graph:
            problems.append(f"'{name}' no está en el grafo.")
        elif name in (request.treatment, request.outcome):
            problems.append(f"'{name}' es el tratamiento o el resultado: no se ajusta por ella.")
        elif name in messages:
            problems.append(f"{messages[name]} Ajustar por {name} puede sesgar el efecto total.")
        elif name not in observed:
            problems.append(f"'{name}' está marcada como no observada: no se puede ajustar por ella.")

    usable = proposed & g.allowed_adjustments(graph, request.treatment, request.outcome, observed)
    open_path = g.open_backdoor_path(graph, request.treatment, request.outcome, usable)
    if open_path:
        problems.append(f"Queda confusión sin controlar: {open_path}.")
    return ProposedAdjustmentReview(valid=not problems, problems=problems, open_path=open_path)


def identify(request: IdentifyRequest) -> IdentifyResponse:
    _check_request(request)
    graph = g.build_graph(request.dag)
    treatment, outcome = request.treatment, request.outcome
    observed = {n.name for n in request.dag.nodes if n.observed}

    adjustment_set = g.minimal_adjustment_set(graph, treatment, outcome, observed)
    has_causal_path = nx.has_path(graph, treatment, outcome)

    open_path = None
    if adjustment_set is None:
        widest = g.widest_adjustment(graph, treatment, outcome, observed)
        open_path = g.open_backdoor_path(graph, treatment, outcome, widest)
        if nx.has_path(graph, outcome, treatment):
            explanation = f"En el grafo, {outcome} es causa de {treatment}: el efecto va en el sentido contrario."
        else:
            explanation = (
                f"No se puede separar el efecto de {treatment} de la confusión con las variables observadas. "
                "Alternativas: conseguir el dato que falta, un experimento con asignación al azar u otro método."
            )
    elif adjustment_set:
        explanation = (
            f"Ajustando por {', '.join(adjustment_set)} se bloquea toda la confusión que muestra el grafo."
        )
    else:
        explanation = "El grafo no muestra confusión: no hace falta ajustar por ninguna variable."
    if not has_causal_path:
        explanation += (
            f" Además, {treatment} no llega a {outcome} por ningún camino: el grafo supone que no hay efecto."
        )

    forbidden = _not_adjustable(graph, treatment, outcome)
    return IdentifyResponse(
        identifiable_by_backdoor=adjustment_set is not None,
        adjustment_set=adjustment_set,
        has_causal_path=has_causal_path,
        explanation=explanation,
        open_path=open_path,
        not_adjustable=forbidden,
        proposed_adjustment=_review_proposal(graph, request, observed, forbidden),
    )
