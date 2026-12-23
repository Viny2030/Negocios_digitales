"""
Grafos causales: contratos de /causal/dag/validate y /causal/dag/identify.

El cliente describe qué variable causa a cuál y la API responde si con eso se puede estimar
un efecto y ajustando por qué variables. No recibe datos ni estima nada: un grafo por sí
solo no alcanza para calcular un efecto, y separar los dos pasos obliga a declarar los
supuestos antes de ver los resultados.
"""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

MAX_NODES = 50
MAX_EDGES = 500

NodeName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]


class DagNode(BaseModel):
    name: NodeName
    observed: bool = Field(
        default=True,
        description="False si la variable influye pero no tenés el dato. Declararla igual es lo que "
        "permite detectar que un efecto no se puede estimar.",
    )


class DagEdge(BaseModel):
    source: NodeName = Field(description="La causa")
    target: NodeName = Field(description="El efecto")


class CausalDag(BaseModel):
    # Repeticiones, nodos sin declarar, autolazos y ciclos no se rechazan acá con un 422: los
    # informa /validate, todos juntos (ver graph.find_problems).
    nodes: list[DagNode] = Field(..., min_length=1, max_length=MAX_NODES)
    edges: list[DagEdge] = Field(default_factory=list, max_length=MAX_EDGES)


# La estación y la promoción mueven a la vez el precio y las ventas: son confusores. Las visitas
# son parte del efecto del precio, así que no hay que ajustar por ellas.
EJEMPLO_DAG = {
    "nodes": [{"name": n} for n in ("estacion", "promocion", "precio", "visitas", "ventas")],
    "edges": [
        {"source": "estacion", "target": "precio"},
        {"source": "estacion", "target": "ventas"},
        {"source": "promocion", "target": "precio"},
        {"source": "promocion", "target": "ventas"},
        {"source": "precio", "target": "visitas"},
        {"source": "visitas", "target": "ventas"},
        {"source": "precio", "target": "ventas"},
    ],
}


class DagValidateRequest(CausalDag):
    model_config = ConfigDict(json_schema_extra={"examples": [EJEMPLO_DAG]})


class DagProblem(BaseModel):
    code: str = Field(description="nodo_repetido | arista_repetida | nodo_sin_declarar | autolazo | ciclo")
    message: str
    nodes: list[str]


class DagValidateResponse(BaseModel):
    valid: bool
    problems: list[DagProblem]
    topological_order: list[str] | None = Field(
        description="Las variables ordenadas de causas a efectos. None si el grafo no es válido."
    )


class IdentifyRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "dag": EJEMPLO_DAG,
                    "treatment": "precio",
                    "outcome": "ventas",
                    "proposed_adjustment": ["estacion", "visitas"],
                }
            ]
        }
    )

    dag: CausalDag
    treatment: NodeName = Field(description="La variable cuyo efecto se quiere medir")
    outcome: NodeName = Field(description="La variable sobre la que se mide el efecto")
    proposed_adjustment: list[NodeName] | None = Field(
        default=None,
        max_length=MAX_NODES,
        description="Opcional: las variables por las que pensabas ajustar, para revisar si alcanzan "
        "y si alguna no corresponde.",
    )


class NotAdjustable(BaseModel):
    name: str
    code: str = Field(description="mediador | descendiente")
    message: str


class ProposedAdjustmentReview(BaseModel):
    valid: bool
    problems: list[str]
    open_path: str | None = Field(
        description="Un camino de confusión que queda abierto ajustando por esas variables"
    )


class IdentifyResponse(BaseModel):
    identifiable_by_backdoor: bool = Field(
        description="True si ajustando por variables observadas se puede separar el efecto de la confusión. "
        "False no descarta otros métodos (variables instrumentales, puerta delantera, un experimento)."
    )
    adjustment_set: list[str] | None = Field(
        description="Variables por las que ajustar. Es mínimo: sin alguna de ellas queda confusión. "
        "Puede haber otros igual de válidos. Lista vacía: no hace falta ajustar. None: no existe."
    )
    has_causal_path: bool = Field(
        description="False si en el grafo el tratamiento no llega al resultado: el efecto supuesto es cero"
    )
    explanation: str
    open_path: str | None = Field(
        description="Si no es identificable, un camino de confusión que no se puede cerrar"
    )
    not_adjustable: list[NotAdjustable] = Field(
        description="Consecuencias del tratamiento: ajustar por ellas puede sesgar el efecto total"
    )
    proposed_adjustment: ProposedAdjustmentReview | None
