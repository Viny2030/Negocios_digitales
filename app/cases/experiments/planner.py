"""Tamaño de muestra y reparto al azar de un experimento de precio."""

import math

import numpy as np
from scipy.special import ndtri, stdtrit

from app.cases.experiments.schemas import Assignment, Group, PlanRequest, PlanResponse

MIN_PER_GROUP = 10
# Con menos ventas por grupo, el intervalo del cociente deja de ser confiable.
MIN_SALES_PER_GROUP = 20
# Más allá de esto (un quinto o cinco veces las ventas) no tiene sentido planificar.
MAX_LOG_CHANGE = 1.6


def break_even_change(request: PlanRequest) -> float:
    margin = request.current_price - request.base_cost
    return margin / (request.test_price - request.base_cost) - 1


def assign(request: PlanRequest) -> list[Assignment]:
    """Reparte las unidades por mitades dentro de cada estrato. Se mezcla cada estrato, se ponen
    uno detrás del otro y se alterna: ningún estrato ni el total difieren en más de una unidad."""
    rng = np.random.default_rng(request.seed)
    strata: dict[str, list[int]] = {}
    for i, unit in enumerate(request.units):
        strata.setdefault(unit.stratum or "", []).append(i)
    order = [i for j in rng.permutation(len(strata)) for i in rng.permutation(list(strata.values())[j])]
    first = int(rng.integers(2))
    in_test = {i for position, i in enumerate(order) if (position + first) % 2}
    return [
        Assignment(
            unit_id=unit.unit_id,
            stratum=unit.stratum,
            group=Group.test if i in in_test else Group.control,
            price=request.test_price if i in in_test else request.current_price,
        )
        for i, unit in enumerate(request.units)
    ]


def _units_per_group(log_change: float, mean: float, extra: float, strata: int, alpha: float, power: float) -> int:
    """Unidades por grupo para detectar que las ventas se multiplican por exp(log_change).

    La varianza de las ventas se toma como media + extra * media², así que la del logaritmo del
    promedio de n unidades es (1/media + extra) / n."""
    test_mean = mean * math.exp(log_change)
    variance = 1 / mean + 1 / test_mean + 2 * extra
    n = 0.0
    quantiles = ndtri(1 - alpha / 2) + ndtri(power)
    for _ in range(20):  # con pocas unidades la t pide más que la normal, y depende de n
        new = quantiles**2 * variance / log_change**2
        if abs(new - n) < 0.01:
            break
        n = new
        df = max(2 * n - 1 - strata, 2)
        quantiles = stdtrit(df, 1 - alpha / 2) + stdtrit(df, power)
    return max(math.ceil(n), MIN_PER_GROUP, math.ceil(MIN_SALES_PER_GROUP / min(mean, test_mean)))


def plan(request: PlanRequest) -> PlanResponse:
    sales = np.array(request.baseline_sales, dtype=float)
    mean = float(sales.mean())
    extra = max(float(sales.var(ddof=1)) - mean, 0.0) / mean**2
    strata = len({u.stratum for u in request.units})
    per_group = len(request.units) // 2

    def needed(log_change: float) -> int:
        return _units_per_group(log_change, mean, extra, strata, request.alpha, request.power)

    even = break_even_change(request)
    target = even if request.detectable_change_pct is None else request.detectable_change_pct
    required = needed(math.log1p(target))

    sign = math.copysign(1, target)
    achievable = None
    if needed(sign * MAX_LOG_CHANGE) <= per_group:
        low, high = 1e-4, MAX_LOG_CHANGE
        for _ in range(40):
            middle = (low + high) / 2
            low, high = (low, middle) if needed(sign * middle) <= per_group else (middle, high)
        achievable = math.expm1(sign * high)

    warnings = []
    if required > per_group:
        warnings.append(
            f"Hacen falta {2 * required} unidades y hay {len(request.units)}: es probable que el resultado no sea "
            "concluyente. Sumá unidades, alargá el experimento o probá un cambio de precio mayor."
        )
    if len(sales) < 30:
        warnings.append(
            f"El tamaño se calculó con {len(sales)} datos de ventas pasadas: tomalo como una aproximación."
        )
    return PlanResponse(
        enough_units=required <= per_group,
        required_units=2 * required,
        available_units=len(request.units),
        detectable_change_pct=round(target, 4),
        achievable_change_pct=None if achievable is None else round(achievable, 4),
        break_even_change_pct=round(even, 4),
        assignment=assign(request),
        warnings=warnings,
    )
