"""
Contratos de /causal: grafos, estimación de efectos y lo que se guarda de cada uno.

El cliente describe qué variable causa a cuál y la API responde si con eso se puede estimar
un efecto y ajustando por qué variables. No recibe datos ni estima nada: un grafo por sí
solo no alcanza para calcular un efecto, y separar los dos pasos obliga a declarar los
supuestos antes de ver los resultados.
"""

import datetime as dt
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.schemas.common import ID_MAXIMO, Texto

MAX_NODES = 50
MAX_EDGES = 500


def _storable(value: str) -> str:
    # PostgreSQL no admite el carácter nulo en texto; SQLite sí, así que en local no fallaría.
    if "\x00" in value:
        raise ValueError("no puede contener el carácter nulo")
    return value


NodeName = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64), AfterValidator(_storable)
]
Label = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100), AfterValidator(_storable)
]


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


class UsesDag(BaseModel):
    """Un pedido que usa un grafo: lo trae completo (`dag`) o indica uno guardado (`graph_id`)."""

    dag: CausalDag | None = Field(default=None, description="El grafo completo. Mandá esto o graph_id")
    graph_id: int | None = Field(
        default=None, ge=1, le=ID_MAXIMO, description="Un grafo guardado con POST /causal/graphs, en vez de dag"
    )

    @model_validator(mode="after")
    def _un_solo_grafo(self):
        if (self.dag is None) == (self.graph_id is None):
            raise ValueError("mandá dag o graph_id, uno de los dos")
        return self


class IdentifyRequest(UsesDag):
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


# ---------------------------------------- Estimación (/causal/effects)

MAX_ROWS = 50_000
MIN_ROWS_PER_GROUP = 50
MAX_COLUMNS = 60
MAX_CATEGORIES = 20
# Más allá de esto los cálculos pierden precisión o desbordan.
MAX_ABS_VALUE = 1e12

Cell = bool | int | float | Texto | None


def _example_data() -> dict[str, list]:
    """Datos simulados para /docs. Con descuento se venden 5 unidades más; en temporada alta se
    venden 20 más y hay más descuentos, así que comparar sin ajustar exagera el efecto."""
    data: dict[str, list] = {"temporada_alta": [], "descuento": [], "ventas": []}
    for i in range(240):
        season = i % 2
        discount = int(i % 10 < 7) if season else int(i % 10 < 3)
        data["temporada_alta"].append(season)
        data["descuento"].append(discount)
        data["ventas"].append(50 + 20 * season + 5 * discount + (i * 7) % 11 - 5)
    return data


class EffectRequest(UsesDag):
    model_config = ConfigDict(
        allow_inf_nan=False,
        json_schema_extra={
            "examples": [
                {
                    "dag": {
                        "nodes": [{"name": "temporada_alta"}, {"name": "descuento"}, {"name": "ventas"}],
                        "edges": [
                            {"source": "temporada_alta", "target": "descuento"},
                            {"source": "temporada_alta", "target": "ventas"},
                            {"source": "descuento", "target": "ventas"},
                        ],
                    },
                    "treatment": "descuento",
                    "outcome": "ventas",
                    "data": _example_data(),
                }
            ]
        },
    )

    treatment: NodeName = Field(description="La variable cuyo efecto se mide. En los datos: 0/1 o true/false")
    outcome: NodeName = Field(description="El resultado: numérico, o 0/1")
    data: dict[NodeName, list[Cell]] = Field(
        ...,
        min_length=2,
        max_length=MAX_COLUMNS,
        description="Una lista por variable, todas del mismo largo; cada posición es una observación. "
        "Los textos se toman como categorías. Solo se usan las columnas necesarias.",
    )
    adjustment_set: list[NodeName] | None = Field(
        default=None,
        max_length=MAX_NODES,
        description="Opcional: por qué variables ajustar. Tiene que ser válido según el grafo. "
        "Sin definir, se usa el conjunto mínimo que da /causal/dag/identify.",
    )
    negative_control_outcome: NodeName | None = Field(
        default=None,
        description="Opcional: una columna sobre la que el tratamiento NO pudo influir (por ejemplo, las "
        "ventas del período anterior). Si aparece un efecto, queda confusión sin controlar.",
    )
    seed: int = Field(default=0, ge=0, le=2**32 - 1, description="Con la misma semilla, el mismo resultado")
    save: bool = Field(
        default=False,
        description="True guarda el resultado, el grafo y los parámetros. Los datos no se guardan, solo una "
        "huella. Los nombres de las variables y de sus categorías sí quedan guardados.",
    )
    label: Label | None = Field(default=None, description="Opcional: un nombre para reconocer lo guardado")


class OverlapDiagnostic(BaseModel):
    min_propensity: float
    max_propensity: float
    share_extreme: float = Field(
        description="Proporción de observaciones cuya probabilidad de recibir el tratamiento es menor a 0,05 o mayor a 0,95"
    )
    effective_n_treated: float = Field(description="Tamaño de muestra equivalente después de ponderar")
    effective_n_control: float


class BalanceDiagnostic(BaseModel):
    variable: str
    smd_before: float = Field(description="Diferencia estandarizada entre grupos, sin ajustar")
    smd_after: float = Field(description="La misma, ya ponderada. Conviene menos de 0,1 en valor absoluto")


class NullCheck(BaseModel):
    estimate: float
    ci_95: tuple[float, float]
    passed: bool


class EValue(BaseModel):
    estimate: float = Field(
        description="Qué tan fuerte tendría que ser una causa común omitida, en riesgo relativo con el tratamiento "
        "y con el resultado, para explicar todo el efecto. 1 = nada"
    )
    ci_limit: float = Field(description="Lo mismo, para que el intervalo pase a incluir el cero")


class EffectDiagnostics(BaseModel):
    overlap: OverlapDiagnostic
    balance: list[BalanceDiagnostic]
    placebo: NullCheck = Field(
        description="Efecto de un tratamiento inventado, repartido como el real. Debe dar cero: controla el "
        "cálculo, no la confusión omitida"
    )
    negative_control: NullCheck | None
    e_value: EValue | None


class EffectResponse(BaseModel):
    run_id: int | None = Field(default=None, description="Id de la estimación guardada, si se pidió con save")
    ate: float = Field(
        description="Efecto promedio del tratamiento, en unidades del resultado (en puntos de probabilidad si es 0/1)"
    )
    ci_95: tuple[float, float]
    std_error: float
    unadjusted_difference: float = Field(description="La diferencia simple entre grupos, para comparar")
    adjustment_set: list[str]
    outcome_type: str = Field(description="binario | numerico")
    n: int
    n_treated: int
    n_control: int
    rows_dropped: int = Field(description="Observaciones descartadas por tener algún dato vacío")
    diagnostics: EffectDiagnostics
    warnings: list[str]


# ---------------------------------------- Guardado (/causal/graphs y /causal/runs)


class GraphCreate(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"name": "Ventas y precio", "dag": EJEMPLO_DAG}]})

    name: Label = Field(description="Si ya existe, se crea la versión siguiente")
    dag: CausalDag


class GraphSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    version: int
    created_at: dt.datetime


class GraphOut(GraphSummary):
    dag: CausalDag


class RunSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    label: str | None
    graph_id: int | None = Field(description="None si el pedido trajo el grafo en vez de un graph_id")
    treatment: str
    outcome: str
    ate: float
    ci_low: float
    ci_high: float
    n: int
    warning_count: int
    data_fingerprint: str = Field(
        description="SHA-256 de las columnas usadas. Si dos estimaciones la comparten, usaron los mismos "
        "datos en el mismo orden"
    )
    method_version: str = Field(
        description="Versión del cálculo. Con el mismo pedido, los mismos datos y la misma versión, el "
        "resultado es el mismo"
    )
    created_at: dt.datetime


class RunOut(RunSummary):
    request: dict[str, Any] = Field(description="El pedido, con el grafo usado y sin los datos")
    result: dict[str, Any] = Field(description="La respuesta que dio /causal/effects")
