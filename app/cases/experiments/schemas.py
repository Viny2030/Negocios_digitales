"""
Experimentos de precio: contratos de /experiments/plan y /experiments/analyze.

Un producto, dos precios (el actual y uno de prueba) y una lista de unidades: tiendas, zonas o
días. El azar decide qué precio va en cada una. Así, a diferencia de lo que pasa con el
historial de ventas, ninguna causa sin medir puede explicar de forma sistemática la diferencia.

No se guarda nada. El reparto depende solo del plan y su semilla, así que /analyze recibe el mismo
plan y lo reconstruye: no hace falta informar qué precio tuvo cada unidad.
"""

from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.cases.dynamic_pricing.schemas import PRECIO_MAXIMO, PRECIO_MINIMO, UNIDADES_MAXIMAS

MIN_UNITS = 20
MAX_UNITS = 5_000
MAX_STRATA = 50
MIN_BASELINE = 14
MIN_PRICE_CHANGE = 0.01

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
Price = Annotated[float, Field(ge=PRECIO_MINIMO, le=PRECIO_MAXIMO)]
Sales = Annotated[int, Field(ge=0, le=UNIDADES_MAXIMAS)]


class Unit(BaseModel):
    unit_id: Name = Field(description="Una tienda, una zona o un día")
    stratum: Name | None = Field(
        default=None,
        description="Opcional: un grupo de unidades parecidas (tamaño de tienda, día de la semana). Cada "
        "grupo se reparte por mitades entre los dos precios.",
    )


_WEEKDAYS = ("lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo")
EJEMPLO_PLAN = {
    "base_cost": 100,
    "current_price": 150,
    "test_price": 165,
    "units": [{"unit_id": f"día {i + 1}", "stratum": _WEEKDAYS[i % 7]} for i in range(56)],
    "baseline_sales": [38, 41, 35, 44, 52, 61, 47, 36, 40, 39, 42, 55, 58, 45, 37, 43, 38, 41, 50, 63, 44],
    "seed": 7,
}


class PlanRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, json_schema_extra={"examples": [EJEMPLO_PLAN]})

    base_cost: Price
    current_price: Price
    test_price: Price = Field(description="El precio a probar, más alto o más bajo que el actual")
    min_margin_pct: float = Field(
        default=0.15, ge=0, le=10, description="Margen mínimo sobre el costo que test_price tiene que respetar"
    )
    units: list[Unit] = Field(..., min_length=MIN_UNITS, max_length=MAX_UNITS)
    baseline_sales: list[Sales] = Field(
        ...,
        min_length=MIN_BASELINE,
        max_length=MAX_UNITS,
        description="Ventas pasadas al precio actual, una por unidad y del mismo largo que el experimento: si "
        "la unidad es un día, ventas por día. Incluí los ceros.",
    )
    detectable_change_pct: float | None = Field(
        default=None,
        ge=-0.9,
        le=5,
        description="El cambio de ventas más chico que querés poder detectar: -0.1 es una caída del 10%. Sin "
        "definir, es el que deja la ganancia igual (break_even_change_pct).",
    )
    alpha: float = Field(default=0.05, ge=0.01, le=0.2, description="Riesgo de ver un efecto que no existe")
    power: float = Field(
        default=0.8, ge=0.5, le=0.99, description="Probabilidad de detectar ese cambio, si existe"
    )
    seed: int = Field(default=0, ge=0, le=2**32 - 1, description="Con la misma semilla, el mismo reparto")

    @model_validator(mode="after")
    def _plan_coherente(self) -> "PlanRequest":
        if self.current_price <= self.base_cost:
            raise ValueError("current_price tiene que ser mayor a base_cost: sin ganancia no hay qué comparar")
        if self.test_price < self.base_cost * (1 + self.min_margin_pct) or self.test_price <= self.base_cost:
            raise ValueError("test_price no respeta el margen mínimo sobre base_cost")
        if abs(self.test_price / self.current_price - 1) < MIN_PRICE_CHANGE:
            raise ValueError(f"test_price tiene que diferir del actual al menos un {MIN_PRICE_CHANGE:.0%}")
        if self.detectable_change_pct is not None and abs(self.detectable_change_pct) < 0.01:
            raise ValueError(
                "detectable_change_pct tiene que ser de al menos 0.01 (1%), hacia arriba o hacia abajo"
            )
        if len({u.unit_id for u in self.units}) != len(self.units):
            raise ValueError("hay unit_id repetidos")
        strata = len({u.stratum for u in self.units})
        if strata > min(MAX_STRATA, len(self.units) // 2):
            raise ValueError(
                f"son {strata} estratos: se admiten hasta {MAX_STRATA}, con 2 unidades o más en promedio"
            )
        if not any(self.baseline_sales):
            raise ValueError("baseline_sales no tiene ninguna venta: no se puede calcular el tamaño")
        return self


class Group(str, Enum):
    control = "control"
    test = "prueba"


class Assignment(BaseModel):
    unit_id: str
    stratum: str | None
    group: Group
    price: float


class PlanResponse(BaseModel):
    enough_units: bool = Field(description="Si las unidades alcanzan para detectar el cambio pedido")
    required_units: int = Field(description="Unidades necesarias, sumando los dos grupos")
    available_units: int
    detectable_change_pct: float = Field(description="El cambio de ventas para el que se calculó el tamaño")
    achievable_change_pct: float | None = Field(
        description="El cambio más chico, en esa dirección, que se puede detectar con las unidades disponibles. "
        "None si haría falta uno desmedido"
    )
    break_even_change_pct: float = Field(
        description="El cambio de ventas que deja la ganancia igual. Con un precio mayor, conviene si las "
        "ventas caen menos que esto; con uno menor, si suben más"
    )
    assignment: list[Assignment]
    warnings: list[str]


class UnitSales(BaseModel):
    unit_id: Name
    quantity_sold: Sales


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "plan": EJEMPLO_PLAN,
                    "sales": [
                        {"unit_id": u["unit_id"], "quantity_sold": 36 + (i * 11) % 17 + 4 * (i % 7 > 3)}
                        for i, u in enumerate(EJEMPLO_PLAN["units"])
                    ],
                }
            ]
        }
    )

    plan: PlanRequest = Field(description="El mismo pedido que se mandó a /experiments/plan, sin cambios")
    sales: list[UnitSales] = Field(
        ..., min_length=1, max_length=MAX_UNITS, description="Lo que vendió cada unidad. Incluí los ceros"
    )

    @model_validator(mode="after")
    def _unidades_del_plan(self) -> "AnalyzeRequest":
        reported = [s.unit_id for s in self.sales]
        if len(set(reported)) != len(reported):
            raise ValueError("sales: hay unit_id repetidos")
        if unknown := set(reported) - {u.unit_id for u in self.plan.units}:
            raise ValueError(f"sales: hay unidades que no están en el plan, como '{min(unknown)}'")
        return self


class Verdict(str, Enum):
    better = "conviene"
    worse = "no_conviene"
    unclear = "no_concluyente"


class AnalyzeResponse(BaseModel):
    verdict: Verdict = Field(
        description="Si el precio de prueba da más ganancia que el actual. no_concluyente: el intervalo incluye "
        "las dos posibilidades"
    )
    sales_change_pct: float = Field(description="Cambio en las ventas por unidad con el precio de prueba")
    sales_change_ci: tuple[float, float]
    profit_change_pct: float = Field(description="Cambio en la ganancia (precio menos costo, por las ventas)")
    profit_change_ci: tuple[float, float]
    confidence_level: float = Field(description="Nivel de los intervalos: 1 - alpha")
    elasticity: float = Field(description="La elasticidad que implica el cambio en las ventas")
    n_control: int
    n_test: int
    missing_units: list[str] = Field(description="Unidades del plan sin ventas informadas")
    warnings: list[str]
