# Plataforma B2B de Optimización y ML para Negocios Digitales

Backend (FastAPI) multi-empresa que expone 3 productos de optimización/ML como API:
cada empresa cliente se registra, recibe un API key y consulta decisiones sobre sus
propios datos, aislada del resto de las empresas en la misma plataforma.

> AGREGADO 2026-09-22: este repo pivotó de una plataforma de 4 casos de estudio
> académicos basados en Reinforcement Learning a estos 3 productos, reutilizando la
> misma infraestructura multi-tenant ya validada (auth por API key, aislamiento por
> empresa, rate limiting, versionado de modelos, Alembic, Docker/CI). Si ves
> referencias a `case1`..`case4` en un fork o una copia vieja del código, son de la
> versión anterior.

**Manual de uso, con grafos de funcionamiento y de información:** con la API corriendo,
en `/manual` (español) y `/manual/en` (inglés). Se generan con
`python -m scripts.generar_manual`; si cambia el comportamiento de la API, hay que
actualizar ese script, incluida su sección de limitaciones.

## Productos

| Producto | Endpoint principal | Algoritmo | ¿Entrena algo? |
|---|---|---|---|
| **DynamicPricing API** | `POST /api/v1/dynamic-pricing/price` | Regresión de Poisson de las ventas sobre el precio y el contexto (elasticidad) + `scipy.optimize.minimize_scalar` para el precio que maximiza margen o volumen, con margen mínimo y variación diaria máxima como restricciones | No — stateless por request |
| **SmartRoute Fleet** | `POST /api/v1/smart-route/plan-routes` | VRPTW: heurística de ahorros de Clarke-Wright + mejora local 2-opt, con asignación de vehículos por capacidad, reparación de factibilidad de ventanas horarias y reinserción de las paradas descartadas | No — stateless por request |
| **LeadMatch Engine** | `POST /api/v1/lead-match/match` (+ `POST /api/v1/lead-match/train`) | Regresión logística (`scikit-learn`) para probabilidad de conversión + algoritmo húngaro (`scipy.optimize.linear_sum_assignment`) para la asignación óptima lead-vendedor respetando capacidad | Sí — un clasificador por empresa, entrenado sincrónico (segundos) a partir de un dataset subido |

DynamicPricing y SmartRoute resuelven un problema de optimización distinto en cada
request, con los datos que el cliente manda en el body — no hay estado ni modelo que
versionar. LeadMatch es el único de los 3 con un modelo entrenable por empresa (por
eso es también el único que usa el endpoint de datasets, ver abajo); mientras una
empresa no entrenó nada todavía, el scoring cae a una heurística de respaldo para que
el endpoint funcione desde el día 1 (`used_default_scoring: true` en la respuesta).

Cada producto sigue el mismo patrón interno (`app/cases/<producto>/`):

- `schemas.py` — contratos Pydantic (request/response).
- `service.py` — orquesta la lógica del caso (llama a `optimizer.py`/`solver.py`/
  `matching.py` según el producto) y arma la respuesta.
- `router.py` — expone los endpoints FastAPI, todos detrás de `Depends(get_current_company)`.

Además cada uno tiene sus propios módulos de dominio:

- `dynamic_pricing/elasticity.py` (ajuste de elasticidad) y `optimizer.py` (búsqueda
  del precio óptimo dentro del rango factible).
- `smart_route/solver.py` (Clarke-Wright + 2-opt + asignación de vehículos + reparación
  de factibilidad — el módulo más grande de los 3).
- `lead_match/scoring.py` (wrapper del modelo + heurística de respaldo), `train.py`
  (entrenamiento del pipeline de scikit-learn) y `matching.py` (matching húngaro con
  capacidad y afinidad por especialidad).

### Inferencia causal (`app/cases/causal/`)

No es un cuarto producto: es la base para medir efectos sin confundir causa con coincidencia.
`graph.py` valida el grafo y busca el conjunto mínimo de ajuste con networkx.

- `POST /api/v1/causal/dag/validate` — revisa que el grafo sea un DAG y lista sus problemas.
- `POST /api/v1/causal/dag/identify` — dice si el efecto se puede estimar con las variables
  observadas (criterio de puerta trasera), por cuáles ajustar, y revisa un ajuste propuesto.

- `POST /api/v1/causal/effects` — estima el efecto promedio de un tratamiento 0/1 con AIPW y
  ajuste cruzado (`estimation.py`), por las variables que indica el grafo. Devuelve también
  solapamiento, balance, placebo, control negativo opcional y E-value. Si el efecto no es
  identificable o los grupos no son comparables, responde 422 en vez de un número.

- `/api/v1/causal/graphs` (POST, GET, DELETE) — guarda grafos con nombre y versión, para usar
  `graph_id` en vez de `dag`. Un cambio crea una versión nueva.
- `/api/v1/causal/runs` (GET, DELETE) — las estimaciones pedidas con `save: true`: grafo,
  parámetros, resultado y una huella SHA-256 de los datos.

Los datos nunca se guardan (`storage.py`). Si un cambio en `estimation.py` altera resultados, hay
que subir `METHOD_VERSION`. DynamicPricing y LeadMatch no usan este módulo: DynamicPricing ajusta por el
`context` que trae cada evento, y `/causal/dag/identify` ayuda a elegir qué incluir ahí.

### Experimentos de precio (`app/cases/experiments/`)

El historial de ventas puede esconder una causa que nadie midió; repartir los precios al azar no.

- `POST /api/v1/experiments/plan` — con ventas pasadas, calcula cuántas unidades (tiendas, zonas o
  días) hacen falta y reparte al azar el precio actual y el de prueba, por mitades en cada estrato.
- `POST /api/v1/experiments/analyze` — recibe ese mismo pedido y las ventas de cada unidad, y dice
  cuánto cambiaron las ventas y la ganancia, con intervalo.

No guarda nada: el reparto depende solo del pedido y su semilla. **Cambiar `assign` en `planner.py`
(o la versión de numpy, si cambia su generador) rompe los experimentos en curso**; un test lo
detecta. El ajuste y el intervalo de `app/cases/poisson.py` los comparte con DynamicPricing, que
devuelve el margen de error de la elasticidad en `elasticity_ci_95`.

## Multi-tenant: empresas y datasets

1. La empresa se registra: `POST /api/v1/companies` → recibe un `api_key`, que **se
   muestra solo en esa respuesta** porque la base guarda únicamente su hash. Si se
   pierde o se filtra, se reemplaza con `POST /api/v1/companies/me/rotate-key` (hace
   falta la key vigente; la anterior deja de funcionar en el momento).
2. Todos los endpoints de negocio requieren el header `X-API-Key`.
3. Solo LeadMatch usa datasets: la empresa sube su histórico de leads (CSV) por
   `POST /api/v1/datasets/lead_match`.
4. Dispara el entrenamiento: `POST /api/v1/lead-match/train` con el `dataset_id`
   (corre sincrónico, responde en la misma request — no hace falta cola de tareas).
5. El modelo se guarda versionado en `storage/models/<company_id>/lead_match/versions/`.
   Solo pasa a ser el vigente (puntero `current.json`, el que usa `/lead-match/match`) si
   su AUC llega a 0,55 y no es peor que el del modelo actual medido sobre las mismas filas:
   la respuesta lo indica en `promoted` y `promotion_reason`. Mientras no haya uno
   vigente, se usa la heurística. `GET /api/v1/lead-match/models` lista las versiones y
   `POST /api/v1/lead-match/models/{version_id}/promote` deja vigente cualquiera de ellas.

Esto significa que **no hace falta un repo por empresa**: es una sola plataforma,
aislada por `company_id` tanto en datos (`storage/datasets/<company_id>/...`) como en
modelos (`storage/models/<company_id>/...`).

### Ciclo de vida de un dataset (upload, reemplazo, activación, borrado)

Toda esta lógica vive en `app/services/dataset_ingestion.py` (compartida entre el
router HTTP y `scripts/seed_dataset.py`, ver más abajo), no en el endpoint. Aplica
hoy solo al caso `lead_match` (ver `CaseType` en `app/models/dataset.py`):

- `POST /api/v1/datasets/lead_match` — sube un archivo nuevo. Si su contenido (hash
  sha256) es idéntico al de un dataset ya subido para esa empresa, **no se duplica**:
  se reactiva el existente y se devuelve ese mismo registro. Si el contenido es
  distinto, se crea un dataset nuevo y queda marcado como el **activo** —
  desactivando cualquier otro que lo fuera antes.
- `PUT /api/v1/datasets/lead_match/{dataset_id}` — reemplaza el contenido de un
  dataset ya subido, sobre el mismo `dataset_id` (a diferencia de `POST`, que siempre
  crea uno nuevo o reactiva uno existente). Pensado para corregir un upload con datos
  malos sin dejar "huérfano" el `dataset_id` si ya hay un modelo entrenado que lo
  referencia en su metadata.
- `POST /api/v1/datasets/lead_match/{dataset_id}/activate` — marca un dataset
  anterior como el vigente, sin volver a subir el archivo.
- `DELETE /api/v1/datasets/lead_match/{dataset_id}` — borra el archivo y el
  registro. Si era el dataset activo, la empresa queda sin dataset activo hasta que
  se suba/active otro — no se reactiva ninguno automáticamente.
- `GET /api/v1/datasets/lead_match` — lista todos los datasets subidos por esa
  empresa, con su campo `is_active`.
- `GET /api/v1/datasets/lead_match/{dataset_id}/preview` — primeras filas del CSV,
  útil para validar el mapeo de columnas.

`is_active` es solo metadata para que la empresa sepa cuál es "el" dataset vigente
entre varios subidos: **no** cambia qué usa `/train`, que sigue pidiendo `dataset_id`
explícito.

Se aceptan archivos `.csv`, `.tsv` o `.txt` (sin importar mayúsculas), separados por
`,`, `;` o tabulación (se detecta solo, así que un CSV exportado por Excel en español
funciona tal cual), en UTF-8 (con o sin BOM) o latin-1/cp1252.

Tanto `POST` como `PUT` validan que el CSV traiga al menos 2 de las columnas
esperadas (`EXPECTED_COLUMNS` en `dataset_ingestion.py`: `lead_id`, `origin`,
`time_on_site_minutes`, `company_size`, `rep_id`, `converted`) antes de guardar nada
— si no trae ninguna coincidencia, la respuesta es `400` en vez de aceptarlo igual
como válido. Además, el archivo se guarda en streaming (sin cargar el upload entero
en RAM antes de escribirlo), calculando hash y conteo de filas en la misma pasada.

### Cargar datasets sin pasar por HTTP (desarrollo/tests)

`scripts/seed_dataset.py` inserta un CSV local directo en `storage/datasets/` y la
tabla `datasets`, sin levantar el server ni armar un `curl -F`:

```bash
python -m scripts.seed_dataset --company-id 1 --case lead_match --file synthetic_data/lead_match.csv
# o, equivalente, con el flag genérico:
python -m scripts.seed_dataset --company-id 1 --all-synthetic
```

### Comercio simulado (`scripts/generar_comercio.py`)

«Casa Lumen»: un pedido listo para enviar por cada función, en `app/static/ejemplos/`. La API los
sirve en `/ejemplos/<archivo>`, y el manual explica qué tiene que encontrar cada uno. Se conoce la
respuesta correcta (`VERDAD`), y `tests/test_comercio.py` comprueba que la API la encuentre.

```bash
python -m scripts.generar_comercio      # después de editar el script
```

### Dataset sintético (`generate_synthetic_data.py`)

Regenera `synthetic_data/lead_match.csv` desde cero (`python generate_synthetic_data.py`):
600 leads con `origin`, `time_on_site_minutes`, `company_size`, `rep_id` y una columna
`converted` derivada de un score ponderado (tiempo en sitio + tamaño de empresa + sesgo
por origen + ruido, umbralizado en la mediana) para que tenga señal real que aprender —
`tests/test_lead_match.py` verifica que el modelo entrenado con esto supera a la
heurística de respaldo.

DynamicPricing y SmartRoute no tienen dataset propio: sus requests llevan los datos
necesarios inline (`purchase_events` por SKU en DynamicPricing; `stops`/`vehicles` en
SmartRoute) — no hay nada que subir de antemano para poder llamarlos.

## Estructura del repositorio

```
config.py, database.py, security.py   # config, DB (SQLAlchemy), autenticación por API key
model_registry.py                      # versionado de modelos (usado hoy solo por lead_match)
rate_limit.py                          # rate limiting por API key (slowapi)
migrar.py                              # deja la base en la última versión del esquema
invitar.py                             # invitaciones para registrar empresas
app/
  middleware.py  # tope de tamaño del cuerpo de cada pedido
  models/        # ORM: Company, Dataset, CausalGraph, CausalRun, Invitation
  schemas/       # Pydantic compartidos (CompanyCreate/Out, DatasetOut)
  services/      # dataset_ingestion.py: guardado/hash/activación de datasets; invitations.py
  api/v1/        # router raíz + endpoints de companies y datasets
  cases/
    dynamic_pricing/   # schemas.py, elasticity.py, optimizer.py, service.py, router.py
    poisson.py         # regresión e intervalo que comparten dynamic_pricing y experiments
    experiments/       # schemas.py, planner.py, analysis.py, router.py
    smart_route/       # schemas.py, solver.py, service.py, router.py
    causal/            # schemas.py, graph.py, service.py, estimation.py, effects.py, storage.py, router.py
    lead_match/         # schemas.py, scoring.py, train.py, matching.py, service.py, router.py
  main.py        # instancia FastAPI, monta todos los routers
scripts/
  seed_dataset.py                       # carga de datasets sin pasar por HTTP
tests/
  test_dynamic_pricing.py test_smart_route.py test_lead_match.py test_datasets.py
alembic/         # migraciones (incluye la que retira el esquema de los 4 casos viejos)
dashboard.html   # panel de pruebas técnico (no es UI para clientes, ver abajo)
requirements.txt
Dockerfile / docker-compose.yml
.env.example
```

> Nota: `config.py`, `database.py`, `security.py` y `model_registry.py` viven en la
> raíz del repo (no en `app/core/`, pese a lo que puedan sugerir comentarios viejos).

## Cómo correrlo

Linux/Mac (bash):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env
uvicorn app.main:app --reload
# Docs interactivas: http://localhost:8000/docs
```

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # si falla por ExecutionPolicy: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt -r requirements-dev.txt
Copy-Item .env.example .env
uvicorn app.main:app --reload
# Tests y lint
python -m pytest tests -q
ruff check .
```

O con Docker (incluye Postgres):

```bash
docker compose up --build
```

### Alta por invitación

Con `ENV=production` (la imagen de Docker ya lo define) nadie puede registrarse sin un código de
invitación, de un solo uso, en `invitation_code`. En desarrollo el alta es abierta.
`OPEN_REGISTRATION=true` o `false` lo cambia en cualquiera de los dos casos.

```bash
python invitar.py "Kiosco Ana"            # muestra el código, solo esa vez; vence en 30 días
python invitar.py --listar
python invitar.py --anular 3              # solo si no se usó

docker compose exec api python invitar.py "Kiosco Ana"    # con Docker
```

El comando usa la base de `DATABASE_URL` y la muestra, sin la contraseña, antes de hacer nada. No
hay una ruta de la API para crear invitaciones, a propósito.

## Migraciones (Alembic)

`python migrar.py` deja la base en la última versión del esquema. El contenedor lo corre
antes de levantar la API y, si una migración falla, la API no arranca. Sirve para una base
vacía, para una con migraciones pendientes y para una creada por la API antes de usar
Alembic: en ese caso reconoce la versión por sus tablas y columnas.

En local no hace falta para empezar: con una base vacía, la API crea las tablas y registra
la versión. Si la base quedó atrasada, la API no la modifica; lo avisa en el log.

```bash
# Aplicar todas las migraciones pendientes (incluye la que retira alert_tickets y
# reduce el enum CaseType a solo "lead_match", ver alembic/versions/8324e3a86121_*.py)
alembic upgrade head

# Después de modificar un modelo en app/models/, generar la migración correspondiente
alembic revision --autogenerate -m "descripción del cambio"
# revisar el archivo generado en alembic/versions/ antes de aplicarlo
alembic upgrade head

# Volver atrás un paso
alembic downgrade -1
```

> **Antes de desplegar sobre una base existente, hacé un backup.** La migración que pasa
> las keys a su hash no tiene vuelta atrás, porque una key no se puede recuperar a partir
> de su hash. Las keys ya emitidas siguen funcionando.

`alembic/env.py` ya está cableado a `settings.DATABASE_URL` (mismo `.env` que usa la
API), así que no hace falta tocar `alembic.ini` para apuntar a otra base.

> La migración del pivot (`8324e3a86121`) borra la tabla `alert_tickets` (del caso de
> anomalías viejo) y, solo en Postgres, achica el enum `casetype` a un único valor
> (`lead_match`) — lo que implica borrar cualquier dataset que hubiera quedado
> cargado para los 4 casos viejos. En SQLite (desarrollo/tests) no hace falta migrar
> el enum: `create_all` ya arma la tabla con el valor correcto en cada corrida limpia.

## Ejemplo end-to-end por producto

```bash
# 0) Registrar empresa y guardar el api_key devuelto (con Docker, sumá "invitation_code")
curl -X POST localhost:8000/api/v1/companies -H "Content-Type: application/json" \
  -d '{"name": "Empresa Demo", "contact_email": "demo@empresa.com"}'
```

**DynamicPricing** (sin dataset previo, todo inline):

```bash
curl -X POST localhost:8000/api/v1/dynamic-pricing/price -H "X-API-Key: <API_KEY>" \
  -H "Content-Type: application/json" -d '{
    "skus": [{
      "sku_id": "sku-1", "base_cost": 100, "current_price": 150, "stock": 50,
      "min_margin_pct": 0.15, "max_daily_variation_pct": 0.10,
      "purchase_events": [
        {"price": 140, "quantity_sold": 30}, {"price": 150, "quantity_sold": 22},
        {"price": 160, "quantity_sold": 15}, {"price": 170, "quantity_sold": 9}
      ]
    }],
    "objective": "margin"
  }'
```

**SmartRoute** (sin dataset previo, todo inline):

```bash
curl -X POST localhost:8000/api/v1/smart-route/plan-routes -H "X-API-Key: <API_KEY>" \
  -H "Content-Type: application/json" -d '{
    "depot": {"lat": -34.6037, "lon": -58.3816},
    "stops": [
      {"stop_id": "s1", "location": {"lat": -34.61, "lon": -58.38}, "demand": 5,
       "time_window_start_min": 0, "time_window_end_min": 240},
      {"stop_id": "s2", "location": {"lat": -34.60, "lon": -58.40}, "demand": 8,
       "time_window_start_min": 0, "time_window_end_min": 240}
    ],
    "vehicles": [{"vehicle_id": "v1", "capacity": 20}]
  }'
```

**LeadMatch** (requiere dataset + entrenamiento primero):

```bash
# 1) Subir el histórico de leads
curl -X POST localhost:8000/api/v1/datasets/lead_match \
  -H "X-API-Key: <API_KEY>" -F "file=@synthetic_data/lead_match.csv"

# 1-bis) Alternativa sin HTTP para desarrollo/tests (ver sección de arriba):
#   python -m scripts.seed_dataset --company-id <ID> --case lead_match --file synthetic_data/lead_match.csv

# 2) Entrenar el clasificador de conversión de esta empresa
curl -X POST localhost:8000/api/v1/lead-match/train -H "X-API-Key: <API_KEY>" \
  -H "Content-Type: application/json" -d '{"dataset_id": 1}'

# 3) Pedir el matching lead → vendedor
curl -X POST localhost:8000/api/v1/lead-match/match -H "X-API-Key: <API_KEY>" \
  -H "Content-Type: application/json" -d '{
    "leads": [{"lead_id": "l1", "origin": "paid_ads", "time_on_site_minutes": 22, "company_size": 300}],
    "reps": [{"rep_id": "r1", "capacity": 2}, {"rep_id": "r2", "capacity": 3, "specialties": ["paid_ads"]}]
  }'
```

### Lo mismo desde PowerShell

En Windows PowerShell 5, `curl` es un alias de `Invoke-WebRequest` y no acepta los
flags de arriba. Usá `Invoke-RestMethod` (o `curl.exe` explícito):

```powershell
$B = "http://localhost:8000/api/v1"
$co = Invoke-RestMethod -Method Post "$B/companies" -ContentType "application/json" `
  -Body '{"name": "Empresa Demo", "contact_email": "demo@empresa.com"}'
$H = @{ "X-API-Key" = $co.api_key }

# DynamicPricing
$body = @{
  skus = @(@{ sku_id = "sku-1"; base_cost = 100; current_price = 150; stock = 50
    purchase_events = @(@{price=140;quantity_sold=30}, @{price=150;quantity_sold=22},
                        @{price=160;quantity_sold=15}, @{price=170;quantity_sold=9}) })
  objective = "margin"
} | ConvertTo-Json -Depth 5
Invoke-RestMethod -Method Post "$B/dynamic-pricing/price" -Headers $H -ContentType "application/json" -Body $body

# LeadMatch: subir dataset (curl.exe, porque Invoke-RestMethod -Form requiere PowerShell 7)
curl.exe -X POST "$B/datasets/lead_match" -H "X-API-Key: $($co.api_key)" -F "file=@synthetic_data/lead_match.csv"
Invoke-RestMethod -Method Post "$B/lead-match/train" -Headers $H -ContentType "application/json" -Body '{"dataset_id": 1}'
```

## Panel de pruebas (`dashboard.html`)

Página estática, sin build, pensada para desarrollo/QA técnico (no es una UI para
clientes finales). Lee `/openapi.json` al conectar y arma los formularios de cada
producto automáticamente a partir del schema real de cada endpoint, así que no se
desactualiza si cambia un campo de un `schemas.py`; el pedido de prueba sale del ejemplo
publicado en cada schema. Para usarla: levantar la API (`uvicorn app.main:app --reload`),
abrir http://localhost:8000/dashboard (la sirve la propia API, sin problemas de CORS),
pegar un API key y tocar "Conectar y cargar API". También se puede abrir el archivo
aparte e indicar la URL de la API en el campo correspondiente.

## Fuentes de datos de referencia (para probar sin datos internos)

- **DynamicPricing**: cualquier histórico de ventas con precio y unidades vendidas por
  fecha/SKU sirve para simular `purchase_events` — por ejemplo exports de e-commerce o
  el dataset de [Kaggle Expedia Personalize](https://www.kaggle.com/c/expedia-personalized-sort)
  reagrupado por producto y precio.
- **SmartRoute**: cualquier dataset de VRPTW público (por ejemplo las instancias
  clásicas de Solomon) sirve para probar el solver con volúmenes más grandes que los
  ejemplos sintéticos de los tests.
- **LeadMatch**: exportaciones de CRM (HubSpot/Salesforce) con origen del lead, tiempo
  en sitio y resultado de conversión.

## Límites y seguridad

| Control | Valor | Si se supera |
|---|---|---|
| Pedidos por empresa | 120 por minuto (`/train`: 5; carga de datasets: 10) | 429 |
| Pedidos por IP, en total | 600 por minuto (`IP_RATE_LIMIT`) | 429 |
| Altas de empresa por IP | 10 por hora (`REGISTRATION_RATE_LIMIT`) | 429 |
| Rotaciones de key por IP | 10 por hora | 429 |
| Archivo subido | 25 MB (`MAX_UPLOAD_BYTES`) | 413 |
| Cuerpo JSON | 10 MB (`MAX_JSON_BODY_BYTES`) | 413 |
| DynamicPricing | 500 SKU; 5.000 eventos de compra por SKU; 10 variables de contexto | 422 |
| Experimentos de precio | 20 a 5.000 unidades; 50 estratos; 14 ventas pasadas como mínimo | 422 |
| SmartRoute | 100 paradas y 100 vehículos | 422 |
| Grafos causales | 50 variables y 500 flechas; 200 versiones guardadas por empresa | 422; 409 |
| Estimar un efecto | 50 observaciones por grupo a 50.000 en total; 10 pedidos por minuto; 500 guardadas por empresa | 422; 429; 409 |
| LeadMatch | 1.000 leads, 200 vendedores, 2.000.000 de combinaciones lead x cupo; 100 `specialties` por vendedor, de 100 caracteres | 422 |

También dan 422 los números fuera de rango: más de 1.000.000.000 de unidades (stock o
ventas), ventanas horarias de más de 10.000.000 de minutos, o un `dataset_id` imposible.

## Configuración de producción

Con `ENV=production` (la imagen de Docker ya lo define), la API y `migrar.py` **no arrancan**
si la configuración haría perder datos. El error dice qué falta:

- `DATABASE_URL` apunta a SQLite en vez de a PostgreSQL.
- No se puede escribir en `DATASETS_DIR` o `MODELS_DIR`.
- En Railway, el servicio no tiene un volumen, o esas carpetas quedan fuera de él.

`GET /health` consulta la base y responde 503 si no contesta.

Para Railway, según su documentación de noviembre de 2026 (**todavía no se probó ahí**):

| Qué | Valor |
|---|---|
| `DATABASE_URL` | `${{Postgres.DATABASE_URL}}` |
| Volumen | Montado en `/app/storage`. Solo admite una instancia |
| `RAILWAY_RUN_UID` | `0`: el volumen se monta como root y la imagen usa otro usuario |
| `CLIENT_IP_HEADER` | `X-Real-IP` |
| Healthcheck | `/health` |

**Detrás de cualquier proxy hay que configurar `CLIENT_IP_HEADER` o `TRUSTED_PROXY_HOPS`**
(ver `.env.example`). Si no, todos los clientes parecen tener la IP del proxy y comparten
los límites por IP, incluido el de 10 altas por hora. Al desplegar, comprobá que mandar
`X-Real-IP` a mano no cambie la IP que ve la API: la documentación no aclara si Railway lo pisa.

## Qué falta para producción

- **Autenticación más robusta para empresas**: el alta no verifica el email. Con el alta
  abierta, además, el 409 permite averiguar quién está registrado. Una key no vence hasta que se rote o se marque `is_active=False` a mano.
- **Panel/frontend real para clientes**: `dashboard.html` es un panel de pruebas
  técnico para desarrollo/QA, no una UI pensada para que una empresa cliente use día a
  día.
- **Persistencia/versionado de resultados de SmartRoute y DynamicPricing**: al ser
  stateless por diseño, hoy no queda un historial consultable de qué precio o ruta se
  recomendó en el pasado — si hiciera falta auditar recomendaciones, habría que
  agregar un registro explícito (no forma parte del alcance actual).
- Ya implementado (dejado de referencia): migraciones con Alembic (`alembic/`),
  versionado de modelos por empresa con rollback (`model_registry.py`, usado por
  LeadMatch), rate limiting por empresa (`rate_limit.py`), y validación de esquema de
  CSV al subir un dataset (`dataset_ingestion.py`).
