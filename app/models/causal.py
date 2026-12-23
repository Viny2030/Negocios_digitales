"""Grafos causales y estimaciones que una empresa decide guardar.

Los datos con los que se estimó no se guardan nunca: queda una huella (`data_fingerprint`)
para comprobar si un análisis posterior usó los mismos."""

import datetime as dt

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint

from database import Base


class CausalGraph(Base):
    """Una versión de un grafo. No se modifica: un cambio crea la versión siguiente, así una
    estimación guardada sigue apuntando al grafo con el que se hizo."""

    __tablename__ = "causal_graphs"
    __table_args__ = (
        UniqueConstraint("company_id", "name", "version", name="uq_causal_graphs_company_name_version"),
    )

    id = Column(Integer, primary_key=True)
    company_id = Column(Integer, ForeignKey("companies.id"), nullable=False, index=True)
    name = Column(String(100), nullable=False)
    version = Column(Integer, nullable=False)
    definition = Column(Text, nullable=False)  # JSON de CausalDag
    created_at = Column(DateTime, nullable=False, default=lambda: dt.datetime.now(dt.UTC))


class CausalRun(Base):
    __tablename__ = "causal_runs"

    id = Column(Integer, primary_key=True)
    company_id = Column(Integer, ForeignKey("companies.id"), nullable=False, index=True)
    # Vacío si el pedido trajo el grafo en vez de un graph_id. El grafo usado está siempre en `request`.
    graph_id = Column(Integer, ForeignKey("causal_graphs.id"), nullable=True, index=True)
    label = Column(String(100), nullable=True)
    # Copias de lo que muestra el listado, para no leer los JSON de cada estimación.
    treatment = Column(String(64), nullable=False)
    outcome = Column(String(64), nullable=False)
    ate = Column(Float, nullable=False)
    ci_low = Column(Float, nullable=False)
    ci_high = Column(Float, nullable=False)
    n = Column(Integer, nullable=False)
    warning_count = Column(Integer, nullable=False)
    data_fingerprint = Column(String(64), nullable=False)
    method_version = Column(String(20), nullable=False)
    request = Column(Text, nullable=False)  # JSON del pedido, sin los datos
    result = Column(Text, nullable=False)  # JSON de la respuesta
    created_at = Column(DateTime, nullable=False, default=lambda: dt.datetime.now(dt.UTC))
