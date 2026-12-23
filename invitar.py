"""
Administra las invitaciones para registrar empresas. Usa la base de DATABASE_URL.

    python invitar.py "Kiosco Ana"             # crea una y muestra su código
    python invitar.py "Kiosco Ana" --dias 60   # vence en 60 días (por defecto, 30)
    python invitar.py --listar
    python invitar.py --anular 3               # solo si todavía no se usó

El código se muestra una sola vez: la base guarda solo su huella.
"""

import argparse
import sys

import sqlalchemy as sa

import app.models  # noqa: F401  (registra todos los modelos)
from app.models.invitation import Invitation
from app.services import invitations
from database import SessionLocal, engine


def _days(value: str) -> int:
    days = int(value)
    if not 1 <= days <= 365:
        raise argparse.ArgumentTypeError("tiene que estar entre 1 y 365")
    return days


def _label(value: str) -> str:
    value = value.strip()
    if not 1 <= len(value) <= 100:
        raise argparse.ArgumentTypeError("tiene que tener entre 1 y 100 caracteres")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python invitar.py", description="Invitaciones de empresas")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("nombre", nargs="?", type=_label, help="para quién es la invitación")
    action.add_argument("--listar", action="store_true", help="muestra todas las invitaciones")
    action.add_argument("--anular", type=int, metavar="ID", help="borra una invitación sin usar")
    parser.add_argument("--dias", type=_days, default=invitations.DEFAULT_DAYS, help="días hasta que vence")
    args = parser.parse_args(argv)

    print(f"Base: {engine.url.render_as_string(hide_password=True)}", file=sys.stderr)
    if not sa.inspect(engine).has_table(Invitation.__tablename__):
        print("Falta la tabla de invitaciones: corré `python migrar.py`.", file=sys.stderr)
        return 1

    with SessionLocal() as db:
        if args.listar:
            for item in db.scalars(sa.select(Invitation).order_by(Invitation.id)):
                print(f"{item.id}  {item.label}  vence {item.expires_at:%d/%m/%Y}  {invitations.status(item)}")
        elif args.anular is not None:
            if not invitations.revoke(db, args.anular):
                print(f"No hay una invitación sin usar con id {args.anular}.", file=sys.stderr)
                return 1
            print(f"Invitación {args.anular} anulada.")
        else:
            invitation, code = invitations.create(db, args.nombre, args.dias)
            print(f"Invitación {invitation.id} para {invitation.label}, vence {invitation.expires_at:%d/%m/%Y}.")
            print(f"Código (se muestra solo ahora): {code}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
