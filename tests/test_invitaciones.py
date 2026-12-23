"""Alta de empresas por invitación."""

import datetime as dt
from concurrent.futures import ThreadPoolExecutor

import pytest
import sqlalchemy as sa

import invitar
from app.main import app
from app.models.invitation import Invitation
from app.services import invitations
from config import Settings, get_settings
from database import get_db

URL = "/api/v1/companies"


@pytest.fixture()
def db(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "OPEN_REGISTRATION", False)
    session = next(app.dependency_overrides[get_db]())
    yield session
    session.close()


def _register(client, code=None, email="a@empresa.com"):
    body = {"name": "Empresa", "contact_email": email}
    return client.post(URL, json=body if code is None else {**body, "invitation_code": code})


@pytest.mark.parametrize(
    ("env", "configured", "is_open"),
    [
        ("development", None, True),
        ("production", None, False),
        ("production", True, True),
        ("development", False, False),
    ],
)
def test_en_produccion_es_por_invitacion_salvo_que_se_diga_lo_contrario(env, configured, is_open):
    assert Settings(ENV=env, OPEN_REGISTRATION=configured, _env_file=None).alta_abierta is is_open


@pytest.mark.parametrize("code", [None, "", "  ", "inv_inventado", "ñ\x00"])
def test_sin_un_codigo_valido_no_se_registra(client, db, code):
    resp = _register(client, code)
    assert resp.status_code == 403
    assert "invitación" in resp.json()["detail"]


def test_el_codigo_sirve_una_sola_vez(client, db):
    invitation, code = invitations.create(db, "Ana")
    created = _register(client, f" {code} ")
    assert created.status_code == 201
    assert _register(client, code, "b@empresa.com").status_code == 403
    db.refresh(invitation)
    assert invitation.company_id == created.json()["id"]
    assert invitation.code_hash != code and code not in str(created.json())


def test_un_codigo_vencido_no_sirve(client, db):
    invitation, code = invitations.create(db, "Ana", days=1)
    invitation.expires_at -= dt.timedelta(days=1, seconds=1)
    db.commit()
    assert _register(client, code).status_code == 403
    assert invitations.status(invitation) == "vencida"


def test_si_el_alta_falla_el_codigo_queda_disponible(client, db):
    _, first = invitations.create(db, "Ana")
    _, second = invitations.create(db, "Beto")
    assert _register(client, first).status_code == 201
    assert _register(client, second).status_code == 409  # mismo email
    assert _register(client, second, "b@empresa.com").status_code == 201


def test_sin_invitacion_no_se_puede_averiguar_quien_esta_registrado(client, db):
    _, code = invitations.create(db, "Ana")
    _register(client, code)
    known, unknown = _register(client), _register(client, email="otro@empresa.com")
    assert known.status_code == unknown.status_code == 403
    assert known.json() == unknown.json()


def test_dos_altas_simultaneas_no_comparten_un_codigo(client, db):
    _, code = invitations.create(db, "Ana")
    with ThreadPoolExecutor(8) as pool:
        codes = list(pool.map(lambda i: _register(client, code, f"e{i}@empresa.com").status_code, range(8)))
    assert sorted(codes) == [201] + [403] * 7


def test_con_el_alta_abierta_no_hace_falta_codigo(client):
    assert _register(client).status_code == 201


def test_el_comando_crea_lista_y_anula(client, db, monkeypatch, capsys):
    monkeypatch.setattr(invitar, "engine", db.get_bind())
    monkeypatch.setattr(invitar, "SessionLocal", lambda: next(app.dependency_overrides[get_db]()))

    assert invitar.main(["Kiosco Ana", "--dias", "5"]) == 0
    code = capsys.readouterr().out.split()[-1]
    assert _register(client, code).status_code == 201
    assert invitar.main(["Beto"]) == 0
    beto = db.scalar(sa.select(Invitation.id).where(Invitation.label == "Beto"))
    capsys.readouterr()

    assert invitar.main(["--listar"]) == 0
    listed = capsys.readouterr().out
    assert "Kiosco Ana" in listed and "usada por la empresa" in listed and "disponible" in listed
    assert code not in listed

    assert invitar.main(["--anular", str(beto)]) == 0
    assert invitar.main(["--anular", str(beto)]) == 1
    used = db.scalar(sa.select(Invitation.id).where(Invitation.label == "Kiosco Ana"))
    assert invitar.main(["--anular", str(used)]) == 1


def test_el_comando_avisa_si_falta_migrar(monkeypatch, capsys):
    monkeypatch.setattr(invitar, "engine", sa.create_engine("sqlite://"))
    assert invitar.main(["Ana"]) == 1
    assert "migrar.py" in capsys.readouterr().err
