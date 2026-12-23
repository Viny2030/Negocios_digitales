"""Invitaciones para registrar una empresa. Se crean con `python invitar.py`."""

import datetime as dt

from sqlalchemy import Column, DateTime, ForeignKey, Integer, String

from database import Base


class Invitation(Base):
    __tablename__ = "invitations"

    id = Column(Integer, primary_key=True)
    label = Column(String(100), nullable=False)  # para quién es
    # Solo la huella del código, igual que con las API keys (ver security.py).
    code_hash = Column(String(64), nullable=False, unique=True, index=True)
    created_at = Column(DateTime, nullable=False, default=lambda: dt.datetime.now(dt.UTC))
    expires_at = Column(DateTime, nullable=False)  # en UTC
    used_at = Column(DateTime, nullable=True)
    company_id = Column(Integer, ForeignKey("companies.id"), nullable=True)  # la que se registró con ella
