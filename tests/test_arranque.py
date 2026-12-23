"""Tests de lo que pasa antes de atender pedidos: migrar.py, init_db y las verificaciones de
producción (config.verificar_produccion).

Los tests que usan la fixture `base` corren en SQLite. Con PRUEBAS_POSTGRES_URL definida corren
contra ese PostgreSQL, BORRANDO todo su contenido: así lo hace CI (`-m postgres`). Importa
porque hay diferencias que SQLite no muestra, como el enum casetype."""

import os

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

import database
import migrar
from alembic import command
from app.main import app
from config import Settings, get_settings, verificar_produccion

POSTGRES_URL = os.environ.get("PRUEBAS_POSTGRES_URL")
REVISIONES = [
    "2bbd6bf8f4b4",
    "a7e58d890372",
    "9db23681f9ee",
    "8324e3a86121",
    "c41f7a2e9b10",
    "d5e8a1c3f7b2",
    "e7b3d9f2a4c6",
    "f2c6a8d1b9e3",
]


@pytest.fixture()
def base(tmp_path, monkeypatch):
    """Base vacía, usada por Alembic y por migrar.py."""
    url = POSTGRES_URL or f"sqlite:///{(tmp_path / 'base.db').as_posix()}"
    monkeypatch.setattr(get_settings(), "DATABASE_URL", url)
    engine = sa.create_engine(url)
    if POSTGRES_URL:
        with engine.begin() as conn:
            conn.execute(sa.text("DROP SCHEMA public CASCADE"))
            conn.execute(sa.text("CREATE SCHEMA public"))
    yield engine
    engine.dispose()


def _version(engine) -> str:
    with engine.connect() as conn:
        return conn.execute(sa.text("SELECT version_num FROM alembic_version")).scalar()


def _alembic_check(engine) -> None:
    """Las tablas y columnas de la base coinciden con los modelos."""
    inspector = sa.inspect(engine)
    for tabla in database.Base.metadata.sorted_tables:
        assert {c["name"] for c in inspector.get_columns(tabla.name)} == {c.name for c in tabla.columns}


def test_la_lista_de_revisiones_esta_al_dia():
    """Si se agrega una migración, sumarla acá y revisar migrar.detectar_revision."""
    assert migrar.head_revision() == REVISIONES[-1]


@pytest.mark.postgres
def test_migrar_una_base_vacia(base):
    assert migrar.migrar() == REVISIONES[-1]
    assert _version(base) == REVISIONES[-1]
    _alembic_check(base)


@pytest.mark.postgres
def test_migrar_dos_veces_no_cambia_nada(base):
    migrar.migrar()
    migrar.migrar()
    assert _version(base) == REVISIONES[-1]


@pytest.mark.postgres
@pytest.mark.parametrize("revision", REVISIONES)
def test_migrar_una_base_sin_version_desde_cada_esquema(base, revision):
    command.upgrade(migrar._config(), revision)
    with base.begin() as conn:
        conn.execute(sa.text("DROP TABLE alembic_version"))

    migrar.migrar()

    assert _version(base) == REVISIONES[-1]
    _alembic_check(base)


@pytest.mark.postgres
def test_migrar_conserva_los_datos_y_las_keys(base):
    command.upgrade(migrar._config(), "8324e3a86121")
    with base.begin() as conn:
        conn.execute(
            sa.text(
                "INSERT INTO companies (name, contact_email, api_key, is_active) "
                "VALUES ('Previa', 'Previa@E.com', 'pk_clave_previa', true)"
            )
        )
        conn.execute(sa.text("DROP TABLE alembic_version"))

    migrar.migrar()

    from security import hash_api_key

    with base.connect() as conn:
        fila = conn.execute(sa.text("SELECT name, contact_email, api_key_hash FROM companies")).one()
    assert tuple(fila) == ("Previa", "previa@e.com", hash_api_key("pk_clave_previa"))


@pytest.mark.postgres
def test_migrar_rechaza_una_base_ajena(base):
    with base.begin() as conn:
        conn.execute(sa.text("CREATE TABLE otra_app (id INTEGER)"))
    with pytest.raises(RuntimeError, match="no el esquema de la app"):
        migrar.migrar()
    assert sa.inspect(base).get_table_names() == ["otra_app"]


@pytest.mark.postgres
def test_init_db_registra_la_version_en_una_base_vacia(base, monkeypatch):
    monkeypatch.setattr(database, "engine", base)
    database.init_db()
    assert _version(base) == REVISIONES[-1]
    migrar.migrar()  # antes fallaba con "table already exists"


@pytest.mark.postgres
def test_init_db_no_toca_una_base_atrasada(base, monkeypatch):
    command.upgrade(migrar._config(), "c41f7a2e9b10")
    monkeypatch.setattr(database, "engine", base)
    avisos = []
    monkeypatch.setattr(database.logger, "warning", lambda mensaje, *args: avisos.append(mensaje % args))

    database.init_db()

    assert _version(base) == "c41f7a2e9b10"
    assert "migraciones pendientes" in avisos[0]


# ---------------------------------------- Verificaciones de producción


@pytest.fixture()
def produccion(tmp_path, monkeypatch):
    for variable in ("RAILWAY_ENVIRONMENT_NAME", "RAILWAY_ENVIRONMENT_ID", "RAILWAY_VOLUME_MOUNT_PATH"):
        monkeypatch.delenv(variable, raising=False)

    def crear(**cambios) -> Settings:
        valores = {
            "ENV": "production",
            "DATABASE_URL": "postgresql://u:p@db/x",
            "DATASETS_DIR": str(tmp_path / "storage" / "datasets"),
            "MODELS_DIR": str(tmp_path / "storage" / "models"),
        }
        return Settings(_env_file=None, **{**valores, **cambios})

    return crear


def test_produccion_bien_configurada_arranca(produccion):
    verificar_produccion(produccion())


@pytest.mark.parametrize("env", ["production", "PRODUCTION", " production "])
def test_produccion_rechaza_sqlite(produccion, env):
    with pytest.raises(RuntimeError, match="SQLite"):
        verificar_produccion(produccion(ENV=env, DATABASE_URL="sqlite:///./x.db"))


def test_desarrollo_admite_sqlite(produccion):
    verificar_produccion(produccion(ENV="development", DATABASE_URL="sqlite:///./x.db"))


def test_produccion_rechaza_un_storage_sin_escritura(produccion, tmp_path):
    archivo = tmp_path / "no_es_carpeta"
    archivo.write_text("x")
    with pytest.raises(RuntimeError, match="no se puede escribir en MODELS_DIR.*RAILWAY_RUN_UID=0"):
        verificar_produccion(produccion(MODELS_DIR=str(archivo / "models")))


def test_railway_sin_volumen_no_arranca(produccion, monkeypatch):
    monkeypatch.setenv("RAILWAY_ENVIRONMENT_NAME", "production")
    with pytest.raises(RuntimeError, match="no tiene un volumen"):
        verificar_produccion(produccion())


def test_railway_con_el_volumen_en_otra_carpeta_no_arranca(produccion, monkeypatch, tmp_path):
    monkeypatch.setenv("RAILWAY_ENVIRONMENT_NAME", "production")
    monkeypatch.setenv("RAILWAY_VOLUME_MOUNT_PATH", str(tmp_path / "otra"))
    with pytest.raises(RuntimeError, match="DATASETS_DIR.*fuera del volumen"):
        verificar_produccion(produccion())


def test_railway_con_el_volumen_en_storage_arranca(produccion, monkeypatch, tmp_path):
    monkeypatch.setenv("RAILWAY_ENVIRONMENT_NAME", "production")
    monkeypatch.setenv("RAILWAY_VOLUME_MOUNT_PATH", str(tmp_path / "storage"))
    verificar_produccion(produccion())


def test_la_api_no_arranca_en_produccion_con_sqlite(monkeypatch):
    monkeypatch.setattr(get_settings(), "ENV", "production")
    with pytest.raises(RuntimeError, match="SQLite"), TestClient(app):
        pass


def test_migrar_no_crea_una_base_sqlite_en_produccion(tmp_path, monkeypatch):
    archivo = tmp_path / "nueva.db"
    monkeypatch.setattr(get_settings(), "DATABASE_URL", f"sqlite:///{archivo.as_posix()}")
    monkeypatch.setattr(get_settings(), "ENV", "production")
    with pytest.raises(RuntimeError, match="SQLite"):
        migrar.migrar()
    assert not archivo.exists()


# ---------------------------------------- /health


def test_health_da_503_si_la_base_no_responde(client):
    caida = sa.create_engine("sqlite:////carpeta/que/no/existe/x.db")

    def base_caida():
        db = sessionmaker(bind=caida)()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[database.get_db] = base_caida
    resp = client.get("/health")

    assert resp.status_code == 503
    assert resp.json() == {"status": "unavailable", "database": "error"}
