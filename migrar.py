"""
Deja la base en la última versión del esquema. Lo corre el contenedor antes de levantar la
API (ver Dockerfile); en local: `python migrar.py`.

Cubre tres situaciones:

1. Base vacía: aplica todas las migraciones de Alembic.
2. Base con la tabla `alembic_version`: aplica las migraciones pendientes (un
   `alembic upgrade head` común).
3. Base con tablas pero SIN `alembic_version`: la creó la propia API con `create_all`
   (database.init_db) antes de que hubiera un paso de migración. Ahí `alembic upgrade head`
   fallaba con "table already exists". Se reconoce la versión por la forma del esquema
   (ver `detectar_revision`), se registra con `stamp` y después se aplica lo que falte.

Si una migración no puede correr (por ejemplo, emails repetidos en `companies`), el proceso
termina con error y el contenedor no arranca: es a propósito, para no servir con un esquema
a medias. El mensaje de la migración dice qué resolver.
"""

import logging
from pathlib import Path

import sqlalchemy as sa
from alembic.config import Config
from alembic.script import ScriptDirectory

from alembic import command
from config import get_settings, verificar_produccion

logger = logging.getLogger("migrar")

_ALEMBIC_INI = Path(__file__).resolve().parent / "alembic.ini"

# Revisiones de la cadena, de la más vieja a la más nueva:
#   2bbd6bf8f4b4 -> a7e58d890372 -> 9db23681f9ee -> 8324e3a86121 -> c41f7a2e9b10 -> d5e8a1c3f7b2
#   -> e7b3d9f2a4c6 -> f2c6a8d1b9e3
REV_INICIAL = "2bbd6bf8f4b4"  # companies.api_key en claro; datasets sin content_hash
REV_CONTENT_HASH = "a7e58d890372"  # datasets.content_hash
REV_ALERT_TICKETS = "9db23681f9ee"  # tabla alert_tickets
REV_PIVOT = "8324e3a86121"  # enum casetype solo con lead_match (visible solo en PostgreSQL)
REV_HASH_API_KEY = "c41f7a2e9b10"  # companies.api_key_hash (sin api_key)
REV_EMAIL_UNICO = "d5e8a1c3f7b2"  # índice único en companies.contact_email
REV_CAUSAL = "e7b3d9f2a4c6"  # tablas causal_graphs y causal_runs
REV_INVITACIONES = "f2c6a8d1b9e3"  # tabla invitations


def _config() -> Config:
    return Config(str(_ALEMBIC_INI))


def head_revision() -> str:
    return ScriptDirectory.from_config(_config()).get_current_head()


def _email_es_unico(inspector: sa.Inspector) -> bool:
    indices = inspector.get_indexes("companies")
    if any(ix["unique"] and ix["column_names"] == ["contact_email"] for ix in indices):
        return True
    return any(uc["column_names"] == ["contact_email"] for uc in inspector.get_unique_constraints("companies"))


def _enum_posterior_al_pivot(inspector: sa.Inspector) -> bool:
    if inspector.dialect.name != "postgresql":
        return False
    return any(e["name"] == "casetype" and "lead_match" in e["labels"] for e in inspector.get_enums())


def detectar_revision(inspector: sa.Inspector) -> str:
    """Versión del esquema de una base sin `alembic_version`, deducida de sus tablas y columnas.

    Entre a7e58d890372 y 8324e3a86121 la única diferencia es el enum casetype, que solo existe
    en PostgreSQL. Ahí hay que distinguirlas: reaplicar el pivot sobre un enum ya achicado
    falla, porque la migración nombra los casos viejos. En SQLite no se distinguen y se elige
    la más vieja: reaplicar las dos migraciones es inocuo (crean y borran alert_tickets)."""
    tablas = set(inspector.get_table_names())
    if not {"companies", "datasets"} <= tablas:
        raise RuntimeError(f"La base tiene tablas pero no el esquema de la app: {sorted(tablas)}")

    columnas_companies = {c["name"] for c in inspector.get_columns("companies")}
    columnas_datasets = {c["name"] for c in inspector.get_columns("datasets")}

    if "invitations" in tablas:
        return REV_INVITACIONES
    if "causal_runs" in tablas:
        return REV_CAUSAL
    if "api_key_hash" in columnas_companies:
        return REV_EMAIL_UNICO if _email_es_unico(inspector) else REV_HASH_API_KEY
    if "alert_tickets" in tablas:
        return REV_ALERT_TICKETS
    if _enum_posterior_al_pivot(inspector):
        return REV_PIVOT
    if "content_hash" in columnas_datasets:
        return REV_CONTENT_HASH
    return REV_INICIAL


def migrar() -> str:
    """Lleva la base a la última versión y devuelve la revisión final."""
    settings = get_settings()
    verificar_produccion(settings)
    engine = sa.create_engine(settings.DATABASE_URL)
    try:
        with engine.connect() as conn:
            inspector = sa.inspect(conn)
            tablas = set(inspector.get_table_names())
            sin_version = bool(tablas - {"alembic_version"}) and "alembic_version" not in tablas
            revision_detectada = detectar_revision(inspector) if sin_version else None
    finally:
        engine.dispose()

    cfg = _config()
    if revision_detectada is not None:
        logger.warning(
            "La base no tiene versión de Alembic (la creó la API). Por su esquema está en %s: "
            "se registra esa versión y se aplican las migraciones pendientes.",
            revision_detectada,
        )
        command.stamp(cfg, revision_detectada)
    command.upgrade(cfg, "head")
    return head_revision()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(name)s: %(message)s")
    logger.info("Base en la versión %s", migrar())
