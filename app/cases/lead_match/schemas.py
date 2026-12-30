"""
LeadMatch Engine — Scoring y Enrutamiento Inteligente de Prospectos.

Dos componentes algorítmicos separados, cada uno con su propio módulo:
  - scoring.py: probabilidad de conversión de cada lead (regresión logística
    entrenada con leads históricos de la empresa -- ver /train -- con
    heurística de respaldo si todavía no hay modelo entrenado).
  - matching.py: asignación ponderada lead-vendedor (algoritmo húngaro) que
    combina esa probabilidad con la tasa de cierre histórica y la
    especialidad de cada vendedor, respetando su capacidad de leads del
    período.
"""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.schemas.common import ID_MAXIMO, Texto

# Infinity y NaN se rechazan con 422: con un modelo entrenado, sklearn falla ante un
# infinito y el pedido terminaba en 500 (ver el mismo criterio en dynamic_pricing/schemas.py).
_SOLO_NUMEROS_FINITOS = ConfigDict(allow_inf_nan=False)

# Topes por pedido: el matching arma una matriz de leads x cupos de vendedores en memoria.
MAX_LEADS = 1000
MAX_REPS = 200
MAX_MATCH_CELLS = 2_000_000
# El origen de cada lead se busca en las specialties una vez por combinación: sin tope, un
# solo pedido ocupaba la CPU durante minutos.
MAX_SPECIALTIES = 100
MAX_SPECIALTY_LENGTH = 100

# Techos de las features. Sin ellos, valores sin sentido (company_size cerca de 2**63)
# desbordaban el producto de la regresión logística: no rompía nada (la probabilidad
# quedaba en 0 o 1), pero era una respuesta sin fundamento. Una semana de sesión y 10
# millones de empleados dejan margen de sobra (las empresas más grandes rondan 2,3 M).
MAX_TIME_ON_SITE_MINUTES = 7 * 24 * 60
MAX_COMPANY_SIZE = 10_000_000


class LeadFeatures(BaseModel):
    model_config = _SOLO_NUMEROS_FINITOS

    lead_id: Texto
    origin: str = Field(..., description="Canal de origen del lead, ej. 'paid_ads', 'organic', 'referral'")
    time_on_site_minutes: float = Field(..., ge=0, le=MAX_TIME_ON_SITE_MINUTES)
    company_size: int = Field(
        ..., ge=0, le=MAX_COMPANY_SIZE, description="Cantidad de empleados de la empresa del lead"
    )


class SalesRep(BaseModel):
    model_config = _SOLO_NUMEROS_FINITOS

    rep_id: Texto
    capacity: int = Field(..., ge=0, description="Cuántos leads puede tomar este vendedor en esta ronda")
    historical_close_rate: float = Field(
        default=0.5, ge=0, le=1, description="Tasa de cierre histórica del vendedor, la maneja el CRM del cliente"
    )
    specialties: list[Annotated[str, StringConstraints(max_length=MAX_SPECIALTY_LENGTH)]] = Field(
        default_factory=list,
        max_length=MAX_SPECIALTIES,
        description="Orígenes de lead en los que el vendedor históricamente convierte mejor",
    )


# Ejemplo válido que muestran /docs y dashboard.html: 3 leads y 2 vendedores con cupo.
EJEMPLO_MATCH = {
    "leads": [
        {"lead_id": "lead-1", "origin": "paid_ads", "time_on_site_minutes": 12.5, "company_size": 80},
        {"lead_id": "lead-2", "origin": "organic", "time_on_site_minutes": 3.0, "company_size": 15},
        {"lead_id": "lead-3", "origin": "referral", "time_on_site_minutes": 25.0, "company_size": 400},
    ],
    "reps": [
        {"rep_id": "ana", "capacity": 2, "historical_close_rate": 0.35, "specialties": ["referral"]},
        {"rep_id": "bruno", "capacity": 2, "historical_close_rate": 0.25, "specialties": ["paid_ads"]},
    ],
    "specialty_bonus": 1.2,
}


class MatchRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, json_schema_extra={"examples": [EJEMPLO_MATCH]})

    leads: list[LeadFeatures] = Field(..., min_length=1, max_length=MAX_LEADS)
    reps: list[SalesRep] = Field(..., min_length=1, max_length=MAX_REPS)
    specialty_bonus: float = Field(
        default=1.2,
        ge=1.0,
        description="Multiplicador aplicado cuando el origen del lead está en las specialties del rep",
    )

    @model_validator(mode="after")
    def _ids_unicos(self) -> "MatchRequest":
        lead_ids = [ld.lead_id for ld in self.leads]
        if len(lead_ids) != len(set(lead_ids)):
            raise ValueError("lead_id duplicado en leads")
        rep_ids = [r.rep_id for r in self.reps]
        if len(rep_ids) != len(set(rep_ids)):
            raise ValueError("rep_id duplicado en reps")
        # Un vendedor nunca recibe más leads que los del pedido, así que la capacidad
        # útil se recorta a esa cantidad (lo mismo hace matching.py).
        slots = sum(min(r.capacity, len(self.leads)) for r in self.reps)
        if len(self.leads) * slots > MAX_MATCH_CELLS:
            raise ValueError(
                f"Pedido demasiado grande: {len(self.leads)} leads x {slots} cupos supera el máximo "
                f"de {MAX_MATCH_CELLS} combinaciones. Dividilo en pedidos más chicos."
            )
        return self


class LeadAssignment(BaseModel):
    lead_id: str
    rep_id: str
    conversion_probability: float
    match_score: float = Field(
        description="conversion_probability * afinidad del rep, lo que maximiza el matching"
    )


class MatchResponse(BaseModel):
    assignments: list[LeadAssignment]
    unmatched_leads: list[str] = Field(
        default_factory=list, description="Leads que quedaron sin vendedor por falta de capacidad total"
    )
    used_default_scoring: bool = Field(
        description="True si no había modelo de conversión entrenado y se usó la heurística de respaldo"
    )


class TrainRequest(BaseModel):
    dataset_id: int = Field(..., ge=1, le=ID_MAXIMO)


class TrainResponse(BaseModel):
    status: str
    version_id: str = Field(description="La versión recién entrenada, haya quedado vigente o no")
    metrics: dict
    promoted: bool = Field(description="True si la versión entrenada quedó como vigente")
    promotion_reason: str
    current_version_id: str | None = Field(description="La versión que usa /match en este momento")


class ModelVersion(BaseModel):
    version_id: str
    created_at: str
    metrics: dict
    is_current: bool
