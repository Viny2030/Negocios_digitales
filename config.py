"""
Configuración centralizada del proyecto.
Lee variables de entorno (ver .env.example) usando pydantic-settings.
"""

from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    PROJECT_NAME: str = "Plataforma de Algoritmos Prescriptivos - Negocios Digitales"
    ENV: str = "development"

    # Base de datos (Postgres en producción, SQLite para desarrollo local)
    DATABASE_URL: str = "sqlite:///./prescriptive.db"

    # Seguridad: la autenticación de empresas es por API Key (ver security.py), no por
    # JWT/sesión firmada, así que no hay un SECRET_KEY de firma en uso -- se quitó el que
    # había acá (con un default inseguro, "changeme-in-.env") porque no lo leía ningún
    # módulo del proyecto y solo generaba una falsa sensación de configuración pendiente.
    API_KEY_HEADER: str = "X-API-Key"

    @field_validator("DATABASE_URL")
    @classmethod
    def _normalizar_esquema_postgres(cls, v: str) -> str:
        # Algunos proveedores (Heroku, a veces Railway) entregan "postgres://...", que
        # SQLAlchemy 2.x ya no acepta como alias de "postgresql://".
        # Además, sin driver explícito SQLAlchemy elige uno por defecto, y desde 2.1 ese
        # default es psycopg (v3), no el psycopg2 que instala requirements.txt: la API no
        # arrancaba con un "postgresql://..." común. Se fija psycopg2; una URL que ya
        # nombra su driver ("postgresql+algo://") se respeta tal cual.
        for scheme in ("postgres://", "postgresql://"):
            if v.startswith(scheme):
                return "postgresql+psycopg2://" + v[len(scheme) :]
        return v

    # Carpeta donde se guardan los datasets subidos por cada empresa
    DATASETS_DIR: str = "./storage/datasets"

    # Carpeta donde se guardan los modelos entrenados y versionados (hoy solo LeadMatch, uno por empresa)
    MODELS_DIR: str = "./storage/models"

    CORS_ORIGINS: list[str] = ["*"]

    # Topes de tamaño (bytes). El primero corre para archivos subidos; el segundo, para
    # el resto de los cuerpos (JSON). Ver app/middleware.py.
    MAX_UPLOAD_BYTES: int = 25 * 1024 * 1024
    MAX_JSON_BODY_BYTES: int = 10 * 1024 * 1024

    # Cuotas por empresa (ver app/services/dataset_ingestion.py y model_registry.py). El alta
    # es abierta: sin estos topes, una sola key podía llenar el disco a fuerza de uploads de
    # 25 MB y de reentrenamientos (cada uno deja una versión de modelo guardada).
    MAX_DATASETS_PER_COMPANY: int = 50
    MAX_DATASET_STORAGE_BYTES_PER_COMPANY: int = 500 * 1024 * 1024
    # Versiones de modelo que se conservan por empresa y caso. La vigente nunca se borra.
    MAX_MODEL_VERSIONS: int = 20

    # Límites de pedidos (ver rate_limit.py). IP_RATE_LIMIT es el techo por IP sobre todo
    # el tráfico, y evita que inventar una API key distinta en cada pedido saltee el límite.
    IP_RATE_LIMIT: str = "600/minute"
    DEFAULT_RATE_LIMIT: str = "120/minute"
    REGISTRATION_RATE_LIMIT: str = "10/hour"

    # Cuántos proxies propios hay delante de la API. 0 = expuesta directo (se usa la IP de
    # la conexión). En un PaaS suele ser 1: se toma esa posición contando desde la derecha
    # de X-Forwarded-For, porque lo que está a la izquierda lo puede escribir el cliente.
    TRUSTED_PROXY_HOPS: int = 0

    # No hay cola de tareas ni broker: el scoring de LeadMatch entrena sincrónico en
    # el propio request de /train (ver app/cases/lead_match/train.py), y
    # DynamicPricing/SmartRoute son stateless por request, sin entrenamiento.


@lru_cache
def get_settings() -> Settings:
    return Settings()
