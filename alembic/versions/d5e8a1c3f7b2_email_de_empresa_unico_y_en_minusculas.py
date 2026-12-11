"""email de empresa único y en minúsculas

Pasa los emails existentes a minúsculas y sin espacios (el mismo criterio que aplica
ahora el alta) y crea un índice único. Si ya hay dos empresas con el mismo email, la
migración se detiene sin cambiar nada y lista los emails repetidos: hay que decidir a
mano cuál conservar, porque cada una tiene su propia API key y sus datasets.

Revision ID: d5e8a1c3f7b2
Revises: c41f7a2e9b10
Create Date: 2026-12-11 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "d5e8a1c3f7b2"
down_revision: str | None = "c41f7a2e9b10"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    companies = sa.table("companies", sa.column("id", sa.Integer), sa.column("contact_email", sa.String))
    bind = op.get_bind()

    normalized = sa.func.lower(sa.func.trim(companies.c.contact_email))
    duplicates = bind.execute(
        sa.select(normalized.label("email"), sa.func.count().label("n"))
        .group_by(normalized)
        .having(sa.func.count() > 1)
    ).all()
    if duplicates:
        listed = ", ".join(f"{row.email} ({row.n})" for row in duplicates)
        raise RuntimeError(
            "Hay empresas con el mismo email (sin distinguir mayúsculas): "
            f"{listed}. Resolvé los duplicados antes de migrar."
        )

    bind.execute(companies.update().values(contact_email=normalized))

    with op.batch_alter_table("companies") as batch:
        batch.create_index(op.f("ix_companies_contact_email"), ["contact_email"], unique=True)


def downgrade() -> None:
    # Los emails quedan en minúsculas: el formato original no se guardó.
    with op.batch_alter_table("companies") as batch:
        batch.drop_index(op.f("ix_companies_contact_email"))
