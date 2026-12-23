"""
Estimación de elasticidad precio-demanda:

    E[quantity] = exp(a + b * log(price) + g * contexto)

`b` es la elasticidad-precio de la demanda (típicamente negativa: a mayor precio, menor
cantidad vendida). Se ajusta sobre los `purchase_events` que manda el cliente en cada
request — ver el docstring de schemas.py sobre por qué esto es on-the-fly y no un modelo
entrenado aparte.

Es una regresión de Poisson (pseudo máxima verosimilitud), no mínimos cuadrados sobre
log(quantity). Esa versión tenía que descartar los días sin ventas, porque log(0) no existe,
y son justamente los que muestran que un precio es demasiado alto: con productos de poca
rotación, la demanda parecía menos sensible al precio de lo que es. No hace falta que las
ventas sigan una distribución de Poisson: alcanza con que la forma de la media sea correcta.

El contexto (temporada, promoción, día) entra en la regresión para no atribuirle al precio lo
que se debe a otra cosa: si en temporada alta suben el precio y las ventas, sin ajustar
parece que subir el precio casi no cuesta ventas.

Cuando los datos no permiten estimar `b`, no se inventa un valor para recomendar: el modelo
queda marcado como default, con el motivo, y el optimizador mantiene el precio actual.
"""

import math
from dataclasses import dataclass

import numpy as np

from app.cases.dynamic_pricing.schemas import UNIDADES_MAXIMAS

MIN_OBSERVATIONS_FOR_FIT = 4
MIN_OBSERVATIONS_WITH_SALES = 2
# Cada variable de contexto (o categoría) exige más eventos, para no ajustar el ruido.
OBSERVATIONS_PER_CONTEXT_TERM = 5
# Proporción mínima de la variación del precio que no se explica por el contexto.
MIN_INDEPENDENT_PRICE_VARIATION = 0.01
DEFAULT_ELASTICITY = -1.2
DEFAULT_LOG_INTERCEPT_QUANTITY_AT_PRICE_1 = 3.0  # log(exp(3)) ~= 20 unidades vendidas a price=1 como ancla

Context = dict[str, bool | int | float | str]


@dataclass
class ElasticityModel:
    intercept: float  # a, con el contexto ya incorporado
    slope: float  # b (elasticidad)
    is_default: bool
    default_reason: str = "no se pudo estimar la demanda"
    adjusted_for: tuple[str, ...] = ()
    # El contexto actual traía una categoría sin historial: se usó el promedio de los eventos.
    unknown_context: bool = False

    def expected_quantity(self, price: float) -> float:
        if price <= 0:
            return 0.0
        log_q = self.intercept + self.slope * math.log(price)
        # Recorte a un piso razonable: el modelo log-log nunca toca 0 exactamente,
        # pero para precios muy altos puede predecir fracciones de unidad -- eso
        # está bien para el objetivo de optimización (es una expectativa, no un
        # conteo), no hace falta redondear acá.
        # Techo en el máximo de unidades que admite el esquema: con una pendiente muy empinada,
        # un precio lejos de los observados daba un exponente enorme y math.exp desbordaba
        # (OverflowError -> 500). El stock nunca supera ese techo, así que no recorta nada real.
        return math.exp(min(log_q, math.log(UNIDADES_MAXIMAS)))


def _default(reason: str) -> ElasticityModel:
    return ElasticityModel(
        intercept=DEFAULT_LOG_INTERCEPT_QUANTITY_AT_PRICE_1,
        slope=DEFAULT_ELASTICITY,
        is_default=True,
        default_reason=reason,
    )


def _encode_context(contexts: list[Context], current: Context | None) -> tuple[np.ndarray, np.ndarray | None]:
    """Una columna por variable numérica y una por categoría (menos la primera), más la misma
    codificación del contexto actual. Las columnas quedan estandarizadas, y las que no varían
    se descartan. El contexto actual es None si no se informó o tiene una categoría nueva."""
    columns, now = [], []
    for name in sorted(contexts[0]):
        values = [c[name] for c in contexts]
        present = None if current is None else current[name]
        if isinstance(values[0], str):
            categories = sorted(set(values))
            if present is not None and present not in categories:
                current = None
            for category in categories[1:]:
                columns.append([float(v == category) for v in values])
                now.append(float(present == category))
        else:
            columns.append([float(v) for v in values])
            now.append(0.0 if present is None else float(present))

    x = np.array(columns, dtype=float).reshape(len(columns), len(contexts)).T
    mean, spread = x.mean(axis=0), x.std(axis=0)
    varies = spread > 0
    scaled = (x[:, varies] - mean[varies]) / spread[varies]
    if current is None:
        return scaled, None
    return scaled, (np.array(now)[varies] - mean[varies]) / spread[varies]


def _fit_poisson(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Coeficientes de log E[y] = x·b, por Newton con retroceso. La primera columna es la
    constante. Una penalización mínima mantiene finita la solución cuando no se vendió nada
    por encima de cierto precio (ahí la pendiente óptima sería infinita)."""
    penalty = np.full(x.shape[1], 1e-6 * len(y))
    penalty[0] = 0.0

    def objective(b):
        eta = np.clip(x @ b, -30, 30)
        return float(y @ eta - np.exp(eta).sum() - 0.5 * penalty @ b**2)

    b = np.linalg.lstsq(x, np.log(y + 0.5), rcond=None)[0]
    value = objective(b)
    for _ in range(100):
        mu = np.exp(np.clip(x @ b, -30, 30))
        gradient = x.T @ (y - mu) - penalty * b
        hessian = (x.T * mu) @ x + np.diag(penalty + 1e-12)
        step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
        size = 1.0
        while size > 1e-6 and objective(b + size * step) < value:
            size /= 2
        if size <= 1e-6 or np.abs(step).max() < 1e-9:
            break
        b = b + size * step
        value = objective(b)
    return b


def fit_elasticity(
    events: list[tuple[float, int]],
    contexts: list[Context] | None = None,
    current_context: Context | None = None,
) -> ElasticityModel:
    """`events` es una lista de (price, quantity_sold) y `contexts`, el contexto de cada uno, con
    las mismas variables en todos. La demanda esperada corresponde a `current_context` o, si
    no se informa, al promedio de los contextos observados."""
    keep = [i for i, (p, _q) in enumerate(events) if p > 0]
    price = np.array([events[i][0] for i in keep], dtype=float)
    quantity = np.array([events[i][1] for i in keep], dtype=float)

    if len(price) < MIN_OBSERVATIONS_FOR_FIT or np.unique(price).size < 2:
        return _default(f"hacen falta al menos {MIN_OBSERVATIONS_FOR_FIT} eventos con 2 precios distintos o más")
    if (quantity > 0).sum() < MIN_OBSERVATIONS_WITH_SALES:
        return _default(f"hacen falta al menos {MIN_OBSERVATIONS_WITH_SALES} eventos con ventas")

    names: tuple[str, ...] = ()
    x_context, x_now = np.empty((len(price), 0)), None
    if contexts:
        names = tuple(sorted(contexts[0]))
        x_context, x_now = _encode_context([contexts[i] for i in keep], current_context)
        needed = MIN_OBSERVATIONS_FOR_FIT + OBSERVATIONS_PER_CONTEXT_TERM * x_context.shape[1]
        if len(price) < needed:
            return _default(f"para ajustar por ese contexto hacen falta al menos {needed} eventos")

    log_price = np.log(price)
    centered = log_price - log_price.mean()
    spread = centered.std()
    if spread <= 1e-12:
        return _default("los precios son casi iguales entre sí")
    if x_context.shape[1]:
        explained = x_context @ np.linalg.lstsq(x_context, centered, rcond=None)[0]
        if ((centered - explained) ** 2).sum() < MIN_INDEPENDENT_PRICE_VARIATION * (centered**2).sum():
            return _default("el precio cambió siempre junto con el contexto: no se pueden separar sus efectos")

    # Se trabaja con las ventas divididas por su promedio, para que la escala no afecte el cálculo.
    scale = quantity.mean()
    x = np.column_stack([np.ones(len(price)), centered / spread, x_context])
    b = _fit_poisson(x, quantity / scale)
    slope = float(b[1] / spread)
    if not math.isfinite(slope) or slope >= 0:
        # Pendiente positiva (a más precio, más venta) es económicamente rara y casi
        # siempre síntoma de pocos datos ruidosos o de un efecto de demanda que no es
        # precio (ej. un producto que subió de precio Y de popularidad a la vez). No
        # hay forma de optimizar un precio de forma sensata sobre esa curva (el
        # "óptimo" sería subir el precio sin límite), así que se cae al default en
        # vez de servir una recomendación económicamente inconsistente.
        return _default("las ventas no bajan al subir el precio; puede faltar contexto (temporada, promoción)")

    effects = x_context @ b[2:]
    if x_now is not None:
        context_effect = float(x_now @ b[2:])
    else:
        # Promedio de la demanda entre los contextos observados, no demanda en el contexto promedio.
        top = float(effects.max())
        context_effect = top + math.log(float(np.exp(effects - top).mean()))

    intercept = float(b[0]) + math.log(scale) + context_effect - slope * float(log_price.mean())
    return ElasticityModel(
        intercept=intercept,
        slope=slope,
        is_default=False,
        adjusted_for=names,
        unknown_context=bool(contexts) and current_context is not None and x_now is None,
    )
