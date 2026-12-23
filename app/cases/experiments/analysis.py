"""Resultado de un experimento de precio: cambio en las ventas y en la ganancia."""

import math

import numpy as np

from app.cases.experiments.planner import MIN_PER_GROUP, MIN_SALES_PER_GROUP, assign
from app.cases.experiments.schemas import AnalyzeRequest, AnalyzeResponse, Group, Verdict
from app.cases.poisson import confidence_interval, fit_poisson

MIN_REPORTED_PER_GROUP = 5
MAX_MISSING_GAP = 0.1


class NotAnalyzableError(ValueError):
    """Los resultados no alcanzan para comparar los dos precios."""


def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    plan = request.plan
    assignment = assign(plan)
    sold = {s.unit_id: s.quantity_sold for s in request.sales}
    reported = [a for a in assignment if a.unit_id in sold]
    missing = [a.unit_id for a in assignment if a.unit_id not in sold]

    y = np.array([sold[a.unit_id] for a in reported], dtype=float)
    test = np.array([a.group is Group.test for a in reported])
    n_test, n_control = int(test.sum()), int((~test).sum())
    if min(n_test, n_control) < MIN_REPORTED_PER_GROUP:
        raise NotAnalyzableError(
            f"Hacen falta las ventas de al menos {MIN_REPORTED_PER_GROUP} unidades por precio; hay {n_control} con "
            f"el actual y {n_test} con el de prueba."
        )
    sales_control, sales_test = float(y[~test].sum()), float(y[test].sum())
    if min(sales_control, sales_test) == 0:
        raise NotAnalyzableError("Uno de los dos precios no tuvo ninguna venta: no se puede calcular el cambio.")

    # Un estrato sin ventas no dice nada sobre el cociente entre los dos precios.
    strata = np.array([a.stratum or "" for a in reported])
    informative = [s for s in sorted(set(strata)) if y[strata == s].any()]
    keep = np.isin(strata, informative)
    x = np.column_stack(
        [np.ones(len(y)), test.astype(float), *[(strata == s).astype(float) for s in informative[1:]]]
    )[keep]
    scale = float(y[keep].mean())
    if len(x) <= x.shape[1] or np.linalg.matrix_rank(x) < x.shape[1]:
        raise NotAnalyzableError("Faltan ventas de demasiadas unidades para comparar dentro de cada estrato.")
    b = fit_poisson(x, y[keep] / scale)
    level = 1 - plan.alpha
    low, high = confidence_interval(x, y[keep] / scale, b, scale, index=1, level=level)

    # La ganancia por unidad vendida cambia en un factor conocido: solo las ventas tienen error.
    margin_ratio = (plan.test_price - plan.base_cost) / (plan.current_price - plan.base_cost)
    sales_change, sales_low, sales_high = (_change(v) for v in (b[1], low, high))
    profit_change, profit_low, profit_high = (_change(v + math.log(margin_ratio)) for v in (b[1], low, high))
    verdict = Verdict.better if profit_low > 0 else Verdict.worse if profit_high < 0 else Verdict.unclear

    return AnalyzeResponse(
        verdict=verdict,
        sales_change_pct=round(sales_change, 4),
        sales_change_ci=(round(sales_low, 4), round(sales_high, 4)),
        profit_change_pct=round(profit_change, 4),
        profit_change_ci=(round(profit_low, 4), round(profit_high, 4)),
        confidence_level=round(level, 4),
        elasticity=round(float(b[1]) / math.log(plan.test_price / plan.current_price), 4),
        n_control=n_control,
        n_test=n_test,
        missing_units=missing,
        warnings=_warnings(assignment, missing, n_control, n_test, min(sales_control, sales_test)),
    )


def _change(log_ratio: float) -> float:
    return math.expm1(min(float(log_ratio), 50.0))


def _warnings(assignment: list, missing: list[str], n_control: int, n_test: int, least_sales: float) -> list[str]:
    warnings = []
    if min(n_control, n_test) < MIN_PER_GROUP or least_sales < MIN_SALES_PER_GROUP:
        warnings.append("Hay pocas unidades o pocas ventas en alguno de los precios: el intervalo es aproximado.")
    if missing:
        planned_test = sum(a.group is Group.test for a in assignment)
        lost_test = 1 - n_test / planned_test
        lost_control = 1 - n_control / (len(assignment) - planned_test)
        if abs(lost_test - lost_control) > MAX_MISSING_GAP:
            warnings.append(
                f"Faltan más unidades de un precio que del otro ({lost_control:.0%} con el actual y {lost_test:.0%} con "
                "el de prueba): si faltan por algo relacionado con el precio, el resultado está sesgado."
            )
    return warnings
