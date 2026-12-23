"""
Configuración de base de datos (SQLAlchemy).
Multi-tenant simple: todas las tablas llevan company_id como foreign key,
en vez de una base de datos por empresa (más fácil de operar en el MVP).
"""

import logging

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from config import get_settings

settings = get_settings()

# En Postgres, un tope de espera al conectar: sin él, con la base caída /health queda colgado en
# vez de responder 503. pool_pre_ping descarta las conexiones que murieron al reiniciarse la base.
connect_args = (
    {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {"connect_timeout": 5}
)

engine = create_engine(settings.DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()
logger = logging.getLogger(__name__)


def get_db():
    """Dependency de FastAPI para inyectar una sesión de DB por request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Prepara la base al arrancar la API, sin migrar nunca por su cuenta.

    - Base vacía: crea las tablas y registra la versión actual de Alembic (`stamp head`).
      Antes solo hacía `create_all`, y la base quedaba sin `alembic_version`: el primer
      `alembic upgrade head` posterior fallaba con "table already exists".
    - Base sin versión o con migraciones pendientes: no la toca y lo advierte en el log.
      Migrar es trabajo de `migrar.py`, que el contenedor corre antes de la API (ver
      Dockerfile): hacerlo acá significaría correr migraciones en cada arranque y, con
      varios procesos, en paralelo."""
    import sqlalchemy as sa

    from app.models import causal, company, dataset, invitation  # noqa: F401  (registran los modelos en Base)

    tablas = set(sa.inspect(engine).get_table_names())
    if not tablas:
        Base.metadata.create_all(bind=engine)
        _stamp_head()
        return

    import migrar

    if "alembic_version" not in tablas:
        logger.warning("La base no tiene versión de Alembic: corré `python migrar.py` antes de usarla.")
        return
    with engine.connect() as conn:
        actual = conn.execute(sa.text("SELECT version_num FROM alembic_version")).scalar()
    if actual != migrar.head_revision():
        logger.warning(
            "La base está en la versión %s y hay migraciones pendientes: corré `python migrar.py`.", actual
        )


def _stamp_head() -> None:
    import migrar
    from alembic import command

    command.stamp(migrar._config(), "head")
