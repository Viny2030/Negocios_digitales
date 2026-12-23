"""
Configuración centralizada del proyecto.
Lee variables de entorno (ver .env.example) usando pydantic-settings.
"""

import os
import tempfile
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    PROJECT_NAME: str = "Plataforma de Algoritmos Prescriptivos - Negocios Digitales"
    # "production" activa las verificaciones de verificar_produccion (más abajo). La imagen de
    # Docker ya lo trae puesto (ver Dockerfile).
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

    # Alta de empresas. True: cualquiera puede registrarse. False: hace falta un código de
    # `python invitar.py`. Sin definir: abierta en desarrollo, por invitación en producción.
    OPEN_REGISTRATION: bool | None = None

    # Topes de tamaño (bytes). El primero corre para archivos subidos; el segundo, para
    # el resto de los cuerpos (JSON). Ver app/middleware.py.
    MAX_UPLOAD_BYTES: int = 25 * 1024 * 1024
    MAX_JSON_BODY_BYTES: int = 10 * 1024 * 1024

    # Cuotas por empresa (ver app/services/dataset_ingestion.py y model_registry.py). Sin estos
    # topes, una sola key podía llenar el disco a fuerza de uploads de 25 MB y de
    # reentrenamientos (cada uno deja una versión de modelo guardada).
    MAX_DATASETS_PER_COMPANY: int = 50
    MAX_DATASET_STORAGE_BYTES_PER_COMPANY: int = 500 * 1024 * 1024
    # Versiones de modelo que se conservan por empresa y caso. La vigente nunca se borra.
    MAX_MODEL_VERSIONS: int = 20

    # Límites de pedidos (ver rate_limit.py). IP_RATE_LIMIT es el techo por IP sobre todo
    # el tráfico, y evita que inventar una API key distinta en cada pedido saltee el límite.
    IP_RATE_LIMIT: str = "600/minute"
    DEFAULT_RATE_LIMIT: str = "120/minute"
    REGISTRATION_RATE_LIMIT: str = "10/hour"

    # De dónde sale la IP del cliente cuando hay un proxy delante (ver rate_limit.client_ip).
    # Sin ninguno de los dos se usa la IP de la conexión, que es lo correcto sin proxy.
    #
    # CLIENT_IP_HEADER: header con la IP del cliente que escribe el proxy (en Railway,
    # X-Real-IP). Solo es seguro si el proxy pisa el valor que mande el cliente.
    CLIENT_IP_HEADER: str = ""
    # TRUSTED_PROXY_HOPS: cuántos proxies propios hay delante, si en cambio se usa
    # X-Forwarded-For. Se cuenta desde la derecha: lo de la izquierda lo escribe el cliente.
    TRUSTED_PROXY_HOPS: int = 0

    # No hay cola de tareas ni broker: el scoring de LeadMatch entrena sincrónico en
    # el propio request de /train (ver app/cases/lead_match/train.py), y
    # DynamicPricing/SmartRoute son stateless por request, sin entrenamiento.

    @property
    def es_produccion(self) -> bool:
        return self.ENV.strip().lower() == "production"

    @property
    def alta_abierta(self) -> bool:
        return not self.es_produccion if self.OPEN_REGISTRATION is None else self.OPEN_REGISTRATION


@lru_cache
def get_settings() -> Settings:
    return Settings()


def _error_de_escritura(carpeta: str) -> str | None:
    try:
        os.makedirs(carpeta, exist_ok=True)
        with tempfile.TemporaryFile(dir=carpeta):
            return None
    except OSError as exc:
        return str(exc)


def verificar_produccion(settings: Settings) -> None:
    """En producción, corta el arranque si la configuración haría perder datos. Los tres casos
    pasaban inadvertidos: la API arrancaba, respondía bien y los datos desaparecían después.

    - DATABASE_URL sin definir: usaba SQLite en un archivo dentro del contenedor.
    - storage/ sin permiso de escritura: recién fallaba en la primera carga. Pasa en Railway,
      que monta los volúmenes como root, si falta RAILWAY_RUN_UID=0.
    - Railway sin volumen, o montado en otra carpeta: datasets y modelos se borraban en el
      despliegue siguiente, y LeadMatch volvía a la heurística sin avisar.

    Fuera de producción no hace nada."""
    if not settings.es_produccion:
        return

    problemas: list[str] = []
    if settings.DATABASE_URL.startswith("sqlite"):
        problemas.append("DATABASE_URL apunta a SQLite: definila con la URL de PostgreSQL")

    carpetas = {"DATASETS_DIR": settings.DATASETS_DIR, "MODELS_DIR": settings.MODELS_DIR}
    for variable, carpeta in carpetas.items():
        if error := _error_de_escritura(carpeta):
            problemas.append(f"no se puede escribir en {variable} ({error}); en Railway, definí RAILWAY_RUN_UID=0")

    if os.environ.get("RAILWAY_ENVIRONMENT_NAME") or os.environ.get("RAILWAY_ENVIRONMENT_ID"):
        # Railway define esta variable en los servicios que tienen un volumen.
        volumen = os.environ.get("RAILWAY_VOLUME_MOUNT_PATH")
        if not volumen:
            problemas.append("el servicio no tiene un volumen: montá uno en /app/storage")
        else:
            for variable, carpeta in carpetas.items():
                if not Path(carpeta).resolve().is_relative_to(Path(volumen).resolve()):
                    problemas.append(f"{variable} ({carpeta}) está fuera del volumen montado en {volumen}")

    if problemas:
        raise RuntimeError("Configuración insegura para producción: " + "; ".join(problemas) + ".")
