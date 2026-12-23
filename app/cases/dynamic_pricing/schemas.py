"""
DynamicPricing API — Motor de Fijación Dinámica de Precios.

Contrato de negocio: el cliente (tienda de e-commerce) envía, por SKU, su costo
base, stock actual y los eventos de compra recientes (precio al que se vendió,
cantidad vendida) — la plataforma devuelve el precio recomendado en el momento,
sin necesidad de un paso de entrenamiento previo por separado (ver
elasticity.py: la elasticidad precio-demanda se estima on-the-fly a partir de
`purchase_events` en cada request). Esto es intencional y refleja el I/O
declarado en la propuesta: "el cliente envía vía API su stock, costo base y
eventos de compra; la plataforma devuelve el precio recomendado por SKU en
tiempo real" — no un ciclo async de upload-dataset → /train → esperar.
"""

from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from app.schemas.common import Texto

# El JSON que acepta Python admite Infinity y NaN, y pydantic los deja pasar por defecto
# (ge/gt no rechazan +Infinity). Llegaban al optimizador y terminaban en un 500 o en una
# respuesta con null donde el contrato promete números: se rechazan con 422 en la entrada.
_SOLO_NUMEROS_FINITOS = ConfigDict(allow_inf_nan=False)

# Rango de precios y costos aceptado. Los resultados se redondean a 4 decimales, así que un
# valor menor a 0,0001 no es representable; y cerca del máximo de un float (1e308) los
# cálculos desbordaban: el techo de variación daba infinito (scipy fallaba -> 500) y los
# márgenes, infinito en la respuesta. Lo encontraron las pruebas de propiedades
# (tests/test_propiedades.py).
PRECIO_MINIMO = 0.0001
PRECIO_MAXIMO = 1_000_000_000.0

# Tope de unidades (stock y ventas): un entero de JSON no tiene límite, y uno enorme fallaba al
# pasar a float (OverflowError -> 500).
UNIDADES_MAXIMAS = 1_000_000_000

MAX_CONTEXT_VARIABLES = 10
MAX_CONTEXT_VALUE = 1e12
ContextName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
ContextNumber = Annotated[float, Field(ge=-MAX_CONTEXT_VALUE, le=MAX_CONTEXT_VALUE, allow_inf_nan=False)]
ContextText = Annotated[str, StringConstraints(max_length=64)]
Context = dict[ContextName, bool | ContextNumber | ContextText]


class PricingObjective(str, Enum):
    margin = "margin"  # maximizar beneficio esperado (precio - costo) * demanda
    volume = "volume"  # maximizar volumen esperado dentro de las restricciones


class PurchaseEvent(BaseModel):
    """Una observación histórica de venta a un precio dado. Sirve de insumo para
    estimar la elasticidad precio-demanda del SKU (ver elasticity.py)."""

    model_config = _SOLO_NUMEROS_FINITOS

    price: float = Field(..., ge=PRECIO_MINIMO, le=PRECIO_MAXIMO)
    quantity_sold: int = Field(
        ..., ge=0, le=UNIDADES_MAXIMAS, description="0 también es información: incluí los días sin ventas"
    )
    context: Context | None = Field(
        default=None,
        max_length=MAX_CONTEXT_VARIABLES,
        description="Opcional: lo que influía a la vez en el precio y en las ventas en ese momento (temporada, "
        "promoción, día). Los textos son categorías. Todos los eventos del SKU tienen que traer las mismas "
        "variables. No incluyas consecuencias del precio, como las visitas.",
    )


class SkuPricingRequest(BaseModel):
    model_config = _SOLO_NUMEROS_FINITOS

    sku_id: Texto
    base_cost: float = Field(..., ge=PRECIO_MINIMO, le=PRECIO_MAXIMO, description="Costo unitario del SKU")
    current_price: float = Field(..., ge=PRECIO_MINIMO, le=PRECIO_MAXIMO)
    stock: int = Field(
        ...,
        ge=0,
        le=UNIDADES_MAXIMAS,
        description="Unidades disponibles. Limita la cantidad esperada: no se puede vender más que esto. "
        "Se compara con la demanda estimada, así que debe referirse al mismo período que purchase_events.",
    )
    purchase_events: list[PurchaseEvent] = Field(
        default_factory=list,
        max_length=5000,
        description="Historial reciente de (precio, cantidad vendida). Con pocas "
        "observaciones o precios sin variación no se puede estimar la demanda: el motor no "
        "recomienda un cambio de precio (ver used_default_elasticity).",
    )
    current_context: Context | None = Field(
        default=None,
        max_length=MAX_CONTEXT_VARIABLES,
        description="Opcional: el contexto para el que se pide el precio, con las mismas variables que los "
        "eventos. Sin definir, la demanda esperada es el promedio de los contextos observados.",
    )
    competitor_price: float | None = Field(
        default=None,
        ge=PRECIO_MINIMO,
        le=PRECIO_MAXIMO,
        description="Precio del competidor. Pone un techo según max_competitor_premium_pct.",
    )
    max_competitor_premium_pct: float = Field(
        default=0.10,
        ge=0,
        description="Cuánto por encima de competitor_price se puede vender. El margen mínimo y la "
        "variación diaria tienen prioridad sobre este techo.",
    )
    min_margin_pct: float = Field(
        default=0.15, ge=0, lt=1, description="Margen mínimo exigido sobre el costo base"
    )
    max_daily_variation_pct: float = Field(
        default=0.05, gt=0, le=1, description="Variación máxima permitida respecto al precio actual"
    )

    @field_validator("sku_id")
    @classmethod
    def _sku_id_no_vacio(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("sku_id no puede estar vacío")
        return v

    @model_validator(mode="after")
    def _contexto_coherente(self) -> "SkuPricingRequest":
        contexts = [e.context or {} for e in self.purchase_events]
        if self.current_context and not any(contexts):
            raise ValueError("current_context requiere que los purchase_events también traigan context")
        reference = contexts[0] if contexts else {}
        for context in [*contexts, *([self.current_context] if self.current_context else [])]:
            if context.keys() != reference.keys():
                raise ValueError(
                    "todos los purchase_events (y current_context) tienen que traer las mismas variables"
                )
            for name, value in context.items():
                if isinstance(value, str) != isinstance(reference[name], str):
                    raise ValueError(f"context: '{name}' mezcla números y textos")
        return self


# Ejemplo válido que muestran /docs y dashboard.html (antes armaban uno con ceros y textos
# vacíos que el propio endpoint rechazaba con 422).
EJEMPLO_PRICING = {
    "objective": "margin",
    "skus": [
        {
            "sku_id": "remera-basica-m",
            "base_cost": 100.0,
            "current_price": 150.0,
            "stock": 40,
            "purchase_events": [
                {"price": 140.0, "quantity_sold": 32},
                {"price": 145.0, "quantity_sold": 27},
                {"price": 150.0, "quantity_sold": 22},
                {"price": 155.0, "quantity_sold": 18},
                {"price": 160.0, "quantity_sold": 15},
            ],
            "competitor_price": 158.0,
        }
    ],
}


class PricingRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [EJEMPLO_PRICING]})

    skus: list[SkuPricingRequest] = Field(..., min_length=1, max_length=500)
    objective: PricingObjective = PricingObjective.margin

    @model_validator(mode="after")
    def _check_unique_sku_ids(self) -> "PricingRequest":
        seen: set[str] = set()
        duplicates: set[str] = set()
        for s in self.skus:
            if s.sku_id in seen:
                duplicates.add(s.sku_id)
            seen.add(s.sku_id)
        if duplicates:
            raise ValueError(f"sku_id duplicado(s) en skus: {sorted(duplicates)}")
        return self


class SkuPricingResult(BaseModel):
    sku_id: str
    recommended_price: float
    expected_quantity: float | None = Field(
        description="Unidades esperadas, limitadas por el stock, en el período de purchase_events. "
        "None si no hubo datos para estimar la demanda."
    )
    expected_margin_pct: float = Field(description="Ganancia como proporción del precio")
    expected_margin_on_cost_pct: float = Field(
        description="Ganancia como proporción del costo: es la que se compara con min_margin_pct"
    )
    expected_profit: float | None = Field(
        description="Ganancia esperada. None si no hubo datos para estimar la demanda."
    )
    elasticity: float | None = Field(
        description="Cuánto cambian las ventas, en %, por cada 1% que sube el precio. "
        "None si no hubo datos propios suficientes."
    )
    elasticity_ci_95: tuple[float, float] | None = Field(
        description="Intervalo de confianza de la elasticidad. Uno muy ancho indica que faltan datos o que "
        "los precios variaron poco"
    )
    adjusted_for: list[str] = Field(description="Variables de contexto por las que se ajustó la elasticidad")
    used_default_elasticity: bool = Field(
        description="True si no se pudo estimar la demanda. El precio no es una recomendación "
        "fundada: se mantiene el actual, ajustado solo si rompe una regla."
    )
    constraints_applied: list[str] = Field(default_factory=list)


class PricingResponse(BaseModel):
    results: list[SkuPricingResult]
