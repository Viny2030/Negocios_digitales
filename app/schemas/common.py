"""Esquemas Pydantic compartidos: empresas y datasets."""

import datetime as dt
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, EmailStr, Field, field_validator

from app.models.dataset import CaseType, DatasetStatus

# Máximo de una columna INTEGER de PostgreSQL. Un id mayor no puede existir, y consultarlo
# hacía fallar al driver (500) en vez de responder que no se encontró.
ID_MAXIMO = 2**31 - 1


def _unicode_valido(value: str) -> str:
    try:
        value.encode()
    except UnicodeEncodeError:
        raise ValueError("tiene caracteres Unicode inválidos") from None
    return value


# Para los textos que la respuesta repite. Un `str` sin otras restricciones deja pasar medio
# carácter ("\ud800"), que después no se puede escribir en la respuesta (500).
Texto = Annotated[str, AfterValidator(_unicode_valido)]


class CompanyCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    contact_email: EmailStr
    invitation_code: Texto | None = Field(
        default=None,
        max_length=100,
        description="Código de invitación, de un solo uso. Hace falta salvo que el alta esté abierta",
    )

    @field_validator("name")
    @classmethod
    def _sin_caracter_nulo(cls, v: str) -> str:
        # PostgreSQL no admite el carácter nulo en texto; SQLite sí, así que en local no fallaba.
        if "\x00" in v:
            raise ValueError("name no puede contener el carácter nulo")
        return v

    @field_validator("contact_email")
    @classmethod
    def _email_en_minusculas(cls, v: str) -> str:
        # EmailStr solo pasa a minúsculas el dominio: "DEMO@x.com" y "demo@x.com" pasaban
        # el chequeo de duplicado como dos empresas distintas.
        return v.strip().lower()


class CompanyOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    contact_email: EmailStr
    api_key_prefix: str = Field(description="Primeros caracteres de la API key, para identificarla")
    is_active: bool
    created_at: dt.datetime


class CompanyWithApiKey(CompanyOut):
    """Solo al registrarse o rotar la key: es la única vez que se muestra en claro."""

    api_key: str


class DatasetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    company_id: int
    case: CaseType
    name: str
    row_count: int
    status: DatasetStatus
    # Dataset vigente para (company_id, case) -- ver app/services/dataset_ingestion.py.
    is_active: bool
    created_at: dt.datetime
    # Solo se completa si el dataset fue reemplazado in-place (PUT /datasets/{case}/{id}).
    updated_at: dt.datetime | None = None
