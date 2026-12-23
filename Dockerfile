FROM python:3.11-slim

WORKDIR /app

# build-essential por si alguna dependencia no trae wheel precompilado para la imagen slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# La app corre sin privilegios de root; solo necesita escribir en storage/.
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p storage/datasets storage/models \
    && chown -R appuser:appuser storage
USER appuser

# Activa las verificaciones de arranque de config.verificar_produccion: exige PostgreSQL y un
# storage/ escribible, en vez de arrancar y perder los datos en el próximo despliegue.
ENV ENV=production

EXPOSE 8000

# Primero deja la base en la última versión del esquema (migrar.py, también reconoce una base
# creada por la API sin versión de Alembic); si una migración falla, la API no arranca.
# Railway (y la mayoría de los PaaS) asigna el puerto en la variable PORT; en local cae a 8000.
# Forma shell (sh -c) para que ${PORT} se expanda; exec para que uvicorn reciba las señales.
# La IP real detrás de un proxy se resuelve en rate_limit.py (CLIENT_IP_HEADER). Por eso
# se apaga el manejo de proxies de uvicorn, que le cree al cliente lo que escriba en X-Forwarded-For.
CMD ["sh", "-c", "python migrar.py && exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --no-proxy-headers"]
