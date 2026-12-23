"""
Efecto promedio de un tratamiento 0/1 (ATE) con un estimador doblemente robusto (AIPW) y
ajuste cruzado.

Combina dos modelos: la probabilidad de recibir el tratamiento según las covariables
(propensión) y el resultado esperado en cada grupo. Si al menos uno de los dos está bien
especificado, la estimación converge al efecto real. Cada observación se predice con modelos
ajustados sin ella, para que el sobreajuste no angoste el intervalo.

Los modelos son lineales (logística y mínimos cuadrados) sobre las covariables, sus cuadrados,
quiebres y productos (ver `expand`). Con las covariables solas, una confusión curva daba un efecto
completamente errado sin que ningún diagnóstico lo mostrara. Una relación más compleja que
eso todavía puede quedar mal ajustada. El intervalo supone observaciones independientes.
"""

import math
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold

FOLDS = 5
# Queda en cada estimación guardada. Subirla al cambiar algo que altere los resultados.
METHOD_VERSION = "1"

Z_95 = 1.959964
# Solo evita dividir por casi cero. No reemplaza al control de solapamiento.
PROPENSITY_CLIP = 0.01
EXTREME_PROPENSITY = 0.05
# Por encima de esto el efecto depende de comparar observaciones que casi no tienen
# equivalente en el otro grupo: se rechaza en vez de devolver un número.
MAX_SHARE_EXTREME = 0.10
WARN_SHARE_EXTREME = 0.02
MIN_EFFECTIVE_N = 30
MAX_SMD_AFTER = 0.1
# Términos de los modelos: al menos esta cantidad de observaciones del grupo más chico por
# término, y nunca más de MAX_TERMS (tiempo de cálculo).
ROWS_PER_TERM = 10
MAX_TERMS = 60


@dataclass
class Estimate:
    ate: float
    std_error: float
    propensity: np.ndarray
    # Medias ajustadas de cada grupo y su influencia por observación, para el riesgo relativo.
    mean_treated: float
    mean_control: float
    influence_treated: np.ndarray
    influence_control: np.ndarray

    @property
    def ci_95(self) -> tuple[float, float]:
        return self.ate - Z_95 * self.std_error, self.ate + Z_95 * self.std_error


def _predict_probability(x_train, y_train, x) -> np.ndarray:
    if x_train.shape[1] == 0 or np.unique(y_train).size < 2:
        return np.full(len(x), y_train.mean())
    return LogisticRegression(max_iter=1000).fit(x_train, y_train).predict_proba(x)[:, 1]


def _predict_mean(x_train, y_train, x) -> np.ndarray:
    if x_train.shape[1] == 0:
        return np.full(len(x), y_train.mean())
    return LinearRegression().fit(x_train, y_train).predict(x)


def _standardize(x: np.ndarray) -> np.ndarray:
    spread = x.std(axis=0)
    varies = spread > 0
    return (x[:, varies] - x[:, varies].mean(axis=0)) / spread[varies]


def _is_numeric(column: np.ndarray) -> bool:
    return np.unique(column).size > 2


def squares(x: np.ndarray) -> np.ndarray:
    """El cuadrado de cada covariable, centrada antes. Las de dos valores no aportan nada."""
    return (x - x.mean(axis=0)) ** 2 if x.shape[1] else x


def term_budget(t: np.ndarray) -> int:
    """Cuántos términos soporta la muestra sin que los modelos la memoricen."""
    return min(int(min(t.sum(), len(t) - t.sum()) // ROWS_PER_TERM), MAX_TERMS)


def _bends(column: np.ndarray) -> np.ndarray:
    """Un cambio de pendiente en cada cuartil: capta umbrales y quiebres."""
    knots = np.unique(np.quantile(column, [0.25, 0.5, 0.75]))
    return np.maximum(column[:, None] - knots, 0)


def expand(x: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, bool]:
    """Agrega, en este orden y mientras la muestra alcance, cuadrados, quiebres y productos.
    Devuelve también si los cuadrados quedaron afuera, para avisarlo."""
    k = x.shape[1]
    numeric = [j for j in range(k) if _is_numeric(x[:, j])]
    budget = term_budget(t)
    if k + len(numeric) > budget:
        return x, bool(numeric)

    z = _standardize_all(x)
    optional = [
        [_bends(z[:, j]) for j in numeric],
        [z[:, [i]] * z[:, [j]] for i in range(k) for j in range(i + 1, k)],
    ]
    terms = [z, squares(z)[:, numeric]]
    count = k + len(numeric)
    for group in optional:
        size = sum(block.shape[1] for block in group)
        if count + size <= budget:
            terms += group
            count += size
    return np.column_stack(terms), False


def _standardize_all(x: np.ndarray) -> np.ndarray:
    spread = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(spread > 0, spread, 1)


def estimate_ate(x: np.ndarray, t: np.ndarray, y: np.ndarray, binary_outcome: bool, seed: int) -> Estimate:
    """`x`: términos de los modelos (n, k), con k posiblemente 0. `t`: 0/1. `y`: resultado."""
    x = _standardize(x)
    n = len(y)
    propensity, expected_treated, expected_control = np.empty(n), np.empty(n), np.empty(n)
    predict_outcome = _predict_probability if binary_outcome else _predict_mean

    for train, test in StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(np.zeros(n), t):
        treated, control = train[t[train] == 1], train[t[train] == 0]
        propensity[test] = _predict_probability(x[train], t[train], x[test])
        expected_treated[test] = predict_outcome(x[treated], y[treated], x[test])
        expected_control[test] = predict_outcome(x[control], y[control], x[test])

    e = np.clip(propensity, PROPENSITY_CLIP, 1 - PROPENSITY_CLIP)
    score_treated = expected_treated + t * (y - expected_treated) / e
    score_control = expected_control + (1 - t) * (y - expected_control) / (1 - e)
    score = score_treated - score_control
    return Estimate(
        ate=float(score.mean()),
        std_error=float(score.std(ddof=1) / math.sqrt(n)),
        propensity=propensity,
        mean_treated=float(score_treated.mean()),
        mean_control=float(score_control.mean()),
        influence_treated=score_treated - score_treated.mean(),
        influence_control=score_control - score_control.mean(),
    )


# ---------------------------------------- Diagnósticos


def _weights(propensity: np.ndarray, t: np.ndarray) -> np.ndarray:
    e = np.clip(propensity, PROPENSITY_CLIP, 1 - PROPENSITY_CLIP)
    return np.where(t == 1, 1 / e, 1 / (1 - e))


def effective_sample_size(propensity: np.ndarray, t: np.ndarray, group: int) -> float:
    w = _weights(propensity, t)[t == group]
    return float(w.sum() ** 2 / (w**2).sum())


def share_extreme(propensity: np.ndarray) -> float:
    return float(np.mean((propensity < EXTREME_PROPENSITY) | (propensity > 1 - EXTREME_PROPENSITY)))


def standardized_differences(x: np.ndarray, t: np.ndarray, propensity: np.ndarray) -> list[tuple[float, float]]:
    """Por covariable, la diferencia de medias entre grupos antes y después de ponderar, en
    desvíos estándar (los de los grupos sin ponderar, en los dos casos)."""
    treated, control = x[t == 1], x[t == 0]
    spread = np.sqrt((treated.var(axis=0, ddof=1) + control.var(axis=0, ddof=1)) / 2)
    before = treated.mean(axis=0) - control.mean(axis=0)
    w = _weights(propensity, t)
    after = np.average(treated, axis=0, weights=w[t == 1]) - np.average(control, axis=0, weights=w[t == 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        return [
            (float(b / s), float(a / s)) if s > 0 else (0.0, 0.0)
            for b, a, s in zip(before, after, spread, strict=True)
        ]


def placebo_estimate(x, t, y, binary_outcome: bool, propensity: np.ndarray, seed: int) -> Estimate | None:
    """Reemplaza el tratamiento por otro sorteado con las mismas probabilidades: depende de las
    covariables igual que el real, pero no puede tener efecto."""
    # La segunda parte de la semilla evita repetir el sorteo con el que el usuario pudo haber
    # simulado sus datos: el tratamiento inventado saldría igual al real.
    fake = np.random.default_rng([seed, 1964]).binomial(1, np.clip(propensity, 0, 1)).astype(float)
    if min(fake.sum(), len(fake) - fake.sum()) < FOLDS:
        return None
    return estimate_ate(x, fake, y, binary_outcome, seed)


def _e_value(risk_ratio: float) -> float:
    rr = max(risk_ratio, 1 / risk_ratio)
    return rr + math.sqrt(rr * (rr - 1))


def e_values(estimate: Estimate, y: np.ndarray, binary_outcome: bool) -> tuple[float, float] | None:
    """E-value (VanderWeele y Ding, 2017) de la estimación y del límite del intervalo más
    cercano a «sin efecto». Con resultado numérico usa su aproximación RR = exp(0,91 d)."""
    if binary_outcome:
        if estimate.mean_treated <= 0 or estimate.mean_control <= 0:
            return None
        log_rr = math.log(estimate.mean_treated / estimate.mean_control)
        influence = (
            estimate.influence_treated / estimate.mean_treated - estimate.influence_control / estimate.mean_control
        )
        error = float(influence.std(ddof=1) / math.sqrt(len(y)))
    else:
        scale = 0.91 / float(y.std(ddof=1))
        log_rr, error = estimate.ate * scale, estimate.std_error * scale

    nearest = max(abs(log_rr) - Z_95 * error, 0.0)
    if abs(log_rr) > 300:  # exp desbordaría; un efecto así de grande no necesita E-value
        return None
    return _e_value(math.exp(log_rr)), _e_value(math.exp(nearest))
