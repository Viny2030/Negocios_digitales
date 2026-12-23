"""Invitaciones: crear, consultar, anular y usar una al registrar una empresa."""

import datetime as dt
import secrets

import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.models.invitation import Invitation
from security import hash_api_key

DEFAULT_DAYS = 30


def _now() -> dt.datetime:
    # Las columnas no llevan zona horaria: se guarda y se compara siempre en UTC.
    return dt.datetime.now(dt.UTC).replace(tzinfo=None)


def create(db: Session, label: str, days: int = DEFAULT_DAYS) -> tuple[Invitation, str]:
    """Devuelve la invitación y su código en claro, que no se puede volver a consultar."""
    code = f"inv_{secrets.token_urlsafe(16)}"
    now = _now()
    invitation = Invitation(
        label=label, code_hash=hash_api_key(code), created_at=now, expires_at=now + dt.timedelta(days=days)
    )
    db.add(invitation)
    db.commit()
    return invitation, code


def claim(db: Session, code: str) -> int | None:
    """Marca la invitación como usada y devuelve su id, o None si no existe, venció o ya se usó.

    No confirma la transacción: si después el alta falla, el rollback la deja disponible. Es un
    solo UPDATE para que dos altas simultáneas no puedan usar el mismo código."""
    now = _now()
    code_hash = hash_api_key(code)
    claimed = db.execute(
        sa.update(Invitation)
        .where(Invitation.code_hash == code_hash, Invitation.used_at.is_(None), Invitation.expires_at > now)
        .values(used_at=now)
    )
    if claimed.rowcount != 1:
        return None
    return db.scalar(sa.select(Invitation.id).where(Invitation.code_hash == code_hash))


def status(invitation: Invitation) -> str:
    if invitation.used_at is not None:
        return f"usada por la empresa {invitation.company_id}"
    if invitation.expires_at <= _now():
        return "vencida"
    return "disponible"


def revoke(db: Session, invitation_id: int) -> bool:
    """Borra una invitación sin usar. Las usadas quedan: dicen con cuál entró cada empresa."""
    deleted = db.execute(sa.delete(Invitation).where(Invitation.id == invitation_id, Invitation.used_at.is_(None)))
    db.commit()
    return deleted.rowcount == 1
