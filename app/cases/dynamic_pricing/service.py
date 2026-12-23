"""Orquesta, por SKU: ajustar la elasticidad a partir de los eventos de compra
enviados y resolver el precio óptimo dentro de las restricciones de negocio."""

import math

from app.cases.dynamic_pricing.elasticity import fit_elasticity
from app.cases.dynamic_pricing.optimizer import optimize_price
from app.cases.dynamic_pricing.schemas import (
    PricingRequest,
    PricingResponse,
    SkuPricingRequest,
    SkuPricingResult,
)


def _round_price_respecting_margin(price: float, margin_floor: float) -> float:
    """Redondea a 4 decimales sin quedar debajo del piso de margen: con un piso de 0.03125,
    round() daba 0.0312 y la recomendación violaba el margen mínimo, que es una regla dura.
    En ese caso se redondea hacia arriba, al primer valor de 4 decimales que lo cumple."""
    rounded = round(price, 4)
    if rounded < margin_floor:
        rounded = round(math.ceil(margin_floor * 10_000 - 1e-9) / 10_000, 4)
    return rounded


def _price_sku(sku: SkuPricingRequest, objective) -> SkuPricingResult:
    events = [(e.price, e.quantity_sold) for e in sku.purchase_events]
    contexts = [e.context for e in sku.purchase_events]
    elasticity = fit_elasticity(events, contexts if all(contexts) else None, sku.current_context)

    optimization = optimize_price(
        elasticity=elasticity,
        base_cost=sku.base_cost,
        current_price=sku.current_price,
        min_margin_pct=sku.min_margin_pct,
        max_daily_variation_pct=sku.max_daily_variation_pct,
        objective=objective,
        stock=sku.stock,
        competitor_price=sku.competitor_price,
        max_competitor_premium_pct=sku.max_competitor_premium_pct,
    )

    price = _round_price_respecting_margin(optimization.price, sku.base_cost * (1 + sku.min_margin_pct))
    quantity = optimization.expected_quantity
    unit_profit = price - sku.base_cost

    constraints = optimization.constraints_applied
    if not elasticity.is_default and not elasticity.adjusted_for:
        constraints.append(
            "sin_contexto: la elasticidad no está ajustada por temporada, promociones ni otras causas -- si "
            "alguna movió a la vez el precio y las ventas, la recomendación está sesgada"
        )
    interval = elasticity.ci_95
    if interval is not None and interval[1] >= 0:
        constraints.append(
            "estimacion_debil: con estos datos no se puede asegurar que las ventas bajen al subir el precio -- "
            "conviene sumar eventos o hacer un experimento antes de seguir la recomendación"
        )
    if elasticity.unknown_context:
        constraints.append(
            "contexto_nuevo: current_context trae una categoría sin historial -- la demanda esperada es el "
            "promedio de los contextos observados"
        )

    return SkuPricingResult(
        sku_id=sku.sku_id,
        recommended_price=price,
        expected_quantity=None if quantity is None else round(quantity, 4),
        expected_margin_pct=round(unit_profit / price, 4),
        expected_margin_on_cost_pct=round(unit_profit / sku.base_cost, 4),
        expected_profit=None if quantity is None else round(unit_profit * quantity, 4),
        elasticity=None if elasticity.is_default else round(elasticity.slope, 4),
        elasticity_ci_95=None if interval is None else (round(interval[0], 4), round(interval[1], 4)),
        adjusted_for=list(elasticity.adjusted_for),
        used_default_elasticity=elasticity.is_default,
        constraints_applied=constraints,
    )


def price_skus(request: PricingRequest) -> PricingResponse:
    results = [_price_sku(sku, request.objective) for sku in request.skus]
    return PricingResponse(results=results)
