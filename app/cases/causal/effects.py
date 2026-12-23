"""Arma la estimación de /causal/effects: el grafo decide el ajuste, los datos se validan, y
el efecto se devuelve junto con sus diagnósticos."""

import numpy as np

from app.cases.causal import estimation as est
from app.cases.causal.schemas import (
    MAX_ABS_VALUE,
    MAX_CATEGORIES,
    MAX_ROWS,
    MIN_ROWS_PER_GROUP,
    BalanceDiagnostic,
    EffectDiagnostics,
    EffectRequest,
    EffectResponse,
    EValue,
    IdentifyRequest,
    NullCheck,
    OverlapDiagnostic,
)
from app.cases.causal.service import identify

# Mínimo de cada resultado (0 y 1) en cada grupo cuando el resultado es binario.
MIN_EVENTS = 10


class EffectNotEstimableError(ValueError):
    """El grafo o los datos no permiten dar una estimación confiable."""


def _adjustment_from_graph(request: EffectRequest) -> list[str]:
    result = identify(
        IdentifyRequest(
            dag=request.dag,
            treatment=request.treatment,
            outcome=request.outcome,
            proposed_adjustment=request.adjustment_set,
        )
    )
    if request.adjustment_set is not None:
        if not result.proposed_adjustment.valid:
            raise EffectNotEstimableError(
                "adjustment_set no es válido según el grafo. " + " ".join(result.proposed_adjustment.problems)
            )
        return sorted(set(request.adjustment_set))
    if result.adjustment_set is None:
        raise EffectNotEstimableError(f"{result.explanation} Camino abierto: {result.open_path}.")
    return result.adjustment_set


def _check_negative_control(request: EffectRequest, adjustment: list[str]) -> None:
    name = request.negative_control_outcome
    if name is None:
        return
    if name in (request.treatment, request.outcome, *adjustment):
        raise EffectNotEstimableError(
            f"negative_control_outcome: '{name}' ya se usa como tratamiento, resultado o ajuste."
        )
    edges = [(e.source, e.target) for e in request.dag.edges]
    reached, pending = set(), [request.treatment]
    while pending:
        current = pending.pop()
        new = {b for a, b in edges if a == current} - reached
        reached |= new
        pending += new
    if name in reached:
        raise EffectNotEstimableError(
            f"negative_control_outcome: en el grafo, {request.treatment} influye sobre '{name}'. "
            "Tiene que ser algo que no pueda cambiar."
        )


def _complete_rows(request: EffectRequest, columns: list[str]) -> tuple[dict[str, list], int]:
    """Las columnas pedidas, sin las observaciones que tienen algún dato vacío en ellas."""
    missing = [c for c in columns if c not in request.data]
    if missing:
        raise EffectNotEstimableError(f"Faltan columnas en data: {', '.join(missing)}.")
    lengths = {len(request.data[c]) for c in columns}
    if len(lengths) > 1:
        raise EffectNotEstimableError("Las columnas de data tienen que tener todas el mismo largo.")
    total = lengths.pop()
    if total > MAX_ROWS:
        raise EffectNotEstimableError(f"Se admiten hasta {MAX_ROWS} observaciones; hay {total}.")

    selected = [request.data[c] for c in columns]
    rows = [row for row in zip(*selected, strict=True) if None not in row]
    kept = [list(column) for column in zip(*rows, strict=True)] if rows else [[] for _ in columns]
    return dict(zip(columns, kept, strict=True)), total - len(rows)


def _numbers(name: str, values: list) -> np.ndarray:
    if any(isinstance(v, str) for v in values):
        raise EffectNotEstimableError(f"'{name}' tiene que ser numérica.")
    if any(abs(v) > MAX_ABS_VALUE for v in values):
        raise EffectNotEstimableError(f"'{name}' tiene valores mayores a {MAX_ABS_VALUE:.0e} en valor absoluto.")
    return np.array(values, dtype=float)


def _binary(name: str, values: list) -> np.ndarray:
    if any(v not in (0, 1) for v in values):
        raise EffectNotEstimableError(f"'{name}' tiene que valer solo 0 o 1 (o true/false).")
    return np.array(values, dtype=float)


def _encode(name: str, values: list) -> list[tuple[str, np.ndarray]]:
    """Una columna numérica queda igual; una de textos, como una columna 0/1 por categoría."""
    texts = sum(isinstance(v, str) for v in values)
    if texts == 0:
        return [(name, _numbers(name, values))]
    if texts != len(values):
        raise EffectNotEstimableError(f"'{name}' mezcla números y textos.")
    categories = sorted(set(values))
    if len(categories) > MAX_CATEGORIES:
        raise EffectNotEstimableError(
            f"'{name}' tiene {len(categories)} categorías; se admiten hasta {MAX_CATEGORIES}. Agrupalas."
        )
    column = np.array(values, dtype=object)
    return [(f"{name}={c}", (column == c).astype(float)) for c in categories]


def _check_groups(t: np.ndarray, y: np.ndarray, binary_outcome: bool) -> None:
    for group, label in ((1, "con tratamiento"), (0, "sin tratamiento")):
        size = int((t == group).sum())
        if size < MIN_ROWS_PER_GROUP:
            raise EffectNotEstimableError(
                f"Hacen falta al menos {MIN_ROWS_PER_GROUP} observaciones completas {label}; hay {size}."
            )
        if binary_outcome:
            positives = int(y[t == group].sum())
            if min(positives, size - positives) < MIN_EVENTS:
                raise EffectNotEstimableError(
                    f"Hacen falta al menos {MIN_EVENTS} resultados de cada tipo en el grupo {label}; "
                    f"hay {positives} con 1 y {size - positives} con 0."
                )
    if np.unique(y).size < 2:
        raise EffectNotEstimableError("El resultado no varía: no hay efecto que medir.")


def _overlap(propensity: np.ndarray, t: np.ndarray) -> OverlapDiagnostic:
    overlap = OverlapDiagnostic(
        min_propensity=round(float(propensity.min()), 4),
        max_propensity=round(float(propensity.max()), 4),
        share_extreme=round(est.share_extreme(propensity), 4),
        effective_n_treated=round(est.effective_sample_size(propensity, t, 1), 1),
        effective_n_control=round(est.effective_sample_size(propensity, t, 0), 1),
    )
    if (
        overlap.share_extreme > est.MAX_SHARE_EXTREME
        or min(overlap.effective_n_treated, overlap.effective_n_control) < est.MIN_EFFECTIVE_N
    ):
        raise EffectNotEstimableError(
            "No hay solapamiento suficiente entre los grupos: según las variables de ajuste, el "
            f"{overlap.share_extreme:.0%} de las observaciones casi siempre o casi nunca recibe el tratamiento, "
            "así que no hay con quién compararlas. Limitá el análisis a los casos en que las dos opciones son "
            "posibles, o hacé un experimento."
        )
    return overlap


def _null_check(estimate: est.Estimate | None, z: float) -> NullCheck | None:
    if estimate is None:
        return None
    low, high = estimate.ci_95
    return NullCheck(
        estimate=estimate.ate, ci_95=(low, high), passed=abs(estimate.ate) <= z * max(estimate.std_error, 1e-300)
    )


def estimate_effect(request: EffectRequest) -> EffectResponse:
    adjustment = _adjustment_from_graph(request)
    _check_negative_control(request, adjustment)

    control_name = request.negative_control_outcome
    columns = [request.treatment, request.outcome, *adjustment, *([control_name] if control_name else [])]
    data, dropped = _complete_rows(request, columns)

    t = _binary(request.treatment, data[request.treatment])
    y = _numbers(request.outcome, data[request.outcome])
    binary_outcome = set(np.unique(y)) <= {0.0, 1.0}
    _check_groups(t, y, binary_outcome)

    encoded = [pair for name in adjustment for pair in _encode(name, data[name])]
    x = np.column_stack([values for _name, values in encoded]) if encoded else np.empty((len(y), 0))

    if x.shape[1] > est.term_budget(t):
        raise EffectNotEstimableError(
            f"Son {x.shape[1]} variables de ajuste (contando una por categoría) y la muestra admite hasta "
            f"{est.term_budget(t)}: hacen falta {est.ROWS_PER_TERM} observaciones del grupo más chico por cada "
            f"una, con un máximo de {est.MAX_TERMS}. Sumá observaciones o agrupá categorías."
        )
    terms, only_linear = est.expand(x, t)

    result = est.estimate_ate(terms, t, y, binary_outcome, request.seed)
    overlap = _overlap(result.propensity, t)
    balance = _balance(encoded, x, t, result.propensity)
    # Con un 5% de falsas alarmas el placebo asustaría sin motivo 1 de cada 20 veces: se pide 3 errores.
    placebo = _null_check(est.placebo_estimate(terms, t, y, binary_outcome, result.propensity, request.seed), z=3)
    negative_control = None
    if control_name:
        w = _numbers(control_name, data[control_name])
        if np.unique(w).size < 2:
            raise EffectNotEstimableError(f"negative_control_outcome: '{control_name}' no varía.")
        negative_control = _null_check(est.estimate_ate(terms, t, w, False, request.seed), z=est.Z_95)
    e_value = est.e_values(result, y, binary_outcome)

    return EffectResponse(
        ate=result.ate,
        ci_95=result.ci_95,
        std_error=result.std_error,
        unadjusted_difference=float(y[t == 1].mean() - y[t == 0].mean()),
        adjustment_set=adjustment,
        outcome_type="binario" if binary_outcome else "numerico",
        n=len(y),
        n_treated=int(t.sum()),
        n_control=int(len(t) - t.sum()),
        rows_dropped=dropped,
        diagnostics=EffectDiagnostics(
            overlap=overlap,
            balance=balance,
            placebo=placebo,
            negative_control=negative_control,
            e_value=None
            if e_value is None
            else EValue(estimate=round(e_value[0], 3), ci_limit=round(e_value[1], 3)),
        ),
        warnings=_warnings(overlap, balance, placebo, negative_control, dropped, len(y), only_linear),
    )


def _balance(encoded: list, x: np.ndarray, t: np.ndarray, propensity: np.ndarray) -> list[BalanceDiagnostic]:
    """Compara los grupos en el promedio de cada covariable y, si es numérica, también en su
    dispersión: dos grupos pueden tener el mismo promedio y ser muy distintos."""
    names = [name for name, _values in encoded]
    result = []
    for columns, suffix in ((x, ""), (est.squares(x), " (dispersión)")):
        differences = est.standardized_differences(columns, t, propensity)
        for j, (before, after) in enumerate(differences):
            if not suffix or np.unique(x[:, j]).size > 2:
                result.append(
                    BalanceDiagnostic(
                        variable=names[j] + suffix, smd_before=round(before, 4), smd_after=round(after, 4)
                    )
                )
    return result


def _warnings(overlap, balance, placebo, negative_control, dropped: int, n: int, only_linear: bool) -> list[str]:
    warnings = []
    if only_linear:
        warnings.append(
            "Hay pocas observaciones para la cantidad de variables de ajuste: solo se modelaron relaciones "
            "lineales, y una relación curva puede sesgar el resultado."
        )
    if overlap.share_extreme > est.WARN_SHARE_EXTREME:
        warnings.append(
            f"El {overlap.share_extreme:.0%} de las observaciones casi no tiene equivalente en el otro grupo: "
            "el resultado depende bastante de los modelos."
        )
    unbalanced = [b.variable for b in balance if abs(b.smd_after) > est.MAX_SMD_AFTER]
    if unbalanced:
        warnings.append(f"Después de ajustar, los grupos siguen siendo distintos en: {', '.join(unbalanced)}.")
    if placebo is not None and not placebo.passed:
        warnings.append("Un tratamiento inventado dio efecto: los modelos no representan bien estos datos.")
    if negative_control is not None and not negative_control.passed:
        warnings.append(
            "El tratamiento aparece influyendo sobre el control negativo, que no podía cambiar: "
            "probablemente queda confusión sin controlar y el efecto estimado no es confiable."
        )
    if dropped / (n + dropped) > 0.05:
        warnings.append(
            f"Se descartó el {dropped / (n + dropped):.0%} de las observaciones por datos vacíos: "
            "si no faltan al azar, el resultado puede estar sesgado."
        )
    return warnings
