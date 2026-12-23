"""Regresión de Poisson para ventas, compartida por la elasticidad y los experimentos de precio.

Se usa como pseudo máxima verosimilitud: alcanza con que la forma de la media sea correcta, sin
que las ventas sigan una distribución de Poisson. Por eso el error estándar es robusto."""

import numpy as np
from scipy.special import stdtrit


def _penalty(x: np.ndarray) -> np.ndarray:
    penalty = np.full(x.shape[1], 1e-6 * len(x))
    penalty[0] = 0.0
    return penalty


def fit_poisson(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Coeficientes de log E[y] = x·b, por Newton con retroceso. La primera columna es la
    constante. Una penalización mínima mantiene finita la solución cuando no se vendió nada
    por encima de cierto precio (ahí la pendiente óptima sería infinita)."""
    penalty = _penalty(x)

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


def confidence_interval(
    x: np.ndarray, y: np.ndarray, b: np.ndarray, scale: float, index: int, level: float = 0.95
) -> tuple[float, float]:
    """Intervalo del coeficiente `index`. `scale` es por cuánto se dividieron las ventas en `y`.

    El error estándar es robusto (HC2: cada residuo corregido por su influencia) y nunca menor al
    de Poisson. Sin ese piso, un ajuste casi perfecto, como cuando no se vendió nada por encima de
    cierto precio, daría un intervalo muy angosto con muy pocos datos."""
    mu = np.exp(np.clip(x @ b, -30, 30))
    inverse = np.linalg.pinv((x.T * mu) @ x + np.diag(_penalty(x) + 1e-12), hermitian=True)
    influence = np.clip(mu * np.einsum("ij,jk,ik->i", x, inverse, x), 0, 0.99)
    scores = (inverse[index] @ x.T) * (y - mu)
    robust = float((scores**2 / (1 - influence)).sum())
    poisson = float(inverse[index, index]) / scale
    margin = stdtrit(max(len(y) - x.shape[1], 1), (1 + level) / 2) * max(robust, poisson, 0.0) ** 0.5
    return float(b[index] - margin), float(b[index] + margin)
