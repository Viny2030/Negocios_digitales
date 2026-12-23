"""
SmartRoute Fleet — Motor de Ruteo y Despacho Last-Mile.

Contrato de negocio: el cliente manda las coordenadas de recogida/entrega, las
ventanas horarias y los vehículos disponibles; la plataforma devuelve la
asignación de pedidos y la secuencia ordenada de paradas por conductor.
Stateless por diseño (a diferencia de dynamic_pricing/lead_match): no hay un
modelo que entrenar ni versionar -- cada request es un problema de optimización
combinatoria resuelto de punta a punta con los datos que trae (ver solver.py).
"""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.common import Texto

# Infinity y NaN se rechazan con 422 (ver el mismo criterio en dynamic_pricing/schemas.py).
_SOLO_NUMEROS_FINITOS = ConfigDict(allow_inf_nan=False)

# Tope de las ventanas horarias (unos 19 años): un entero de JSON no tiene límite, y uno enorme
# fallaba al compararlo con un float (OverflowError -> 500).
MINUTOS_MAXIMOS = 10_000_000


class GeoPoint(BaseModel):
    model_config = _SOLO_NUMEROS_FINITOS

    lat: float = Field(..., ge=-90, le=90)
    lon: float = Field(..., ge=-180, le=180)


class Stop(BaseModel):
    model_config = _SOLO_NUMEROS_FINITOS

    stop_id: Texto
    location: GeoPoint
    demand: float = Field(..., ge=0, description="Peso/volumen que ocupa en el vehículo")
    time_window_start_min: int = Field(
        ...,
        ge=0,
        le=MINUTOS_MAXIMOS,
        description="Minutos desde el inicio del turno en que se abre la ventana",
    )
    time_window_end_min: int = Field(
        ..., le=MINUTOS_MAXIMOS, description="Minutos desde el inicio del turno en que cierra"
    )
    service_time_min: float = Field(default=5.0, ge=0, description="Minutos que toma la parada en sí")

    @model_validator(mode="after")
    def _ventana_valida(self) -> "Stop":
        if self.time_window_end_min <= self.time_window_start_min:
            raise ValueError(f"stop {self.stop_id}: time_window_end_min debe ser mayor que time_window_start_min")
        return self


class Vehicle(BaseModel):
    model_config = _SOLO_NUMEROS_FINITOS

    vehicle_id: Texto
    capacity: float = Field(..., gt=0)
    average_speed_kmh: float = Field(default=30.0, gt=0)
    max_route_duration_min: float = Field(default=480.0, gt=0)


# Ejemplo válido que muestran /docs y dashboard.html: un depósito y paradas a pocos km.
EJEMPLO_RUTEO = {
    "depot": {"lat": -34.6037, "lon": -58.3816},
    "stops": [
        {
            "stop_id": "pedido-1",
            "location": {"lat": -34.5875, "lon": -58.4200},
            "demand": 3,
            "time_window_start_min": 0,
            "time_window_end_min": 120,
        },
        {
            "stop_id": "pedido-2",
            "location": {"lat": -34.6158, "lon": -58.4333},
            "demand": 2,
            "time_window_start_min": 30,
            "time_window_end_min": 180,
        },
        {
            "stop_id": "pedido-3",
            "location": {"lat": -34.6345, "lon": -58.3631},
            "demand": 4,
            "time_window_start_min": 60,
            "time_window_end_min": 240,
        },
        {
            "stop_id": "pedido-4",
            "location": {"lat": -34.5711, "lon": -58.3925},
            "demand": 1,
            "time_window_start_min": 0,
            "time_window_end_min": 240,
        },
    ],
    "vehicles": [
        {"vehicle_id": "moto-1", "capacity": 5},
        {"vehicle_id": "camioneta-1", "capacity": 10},
    ],
}


class RoutingRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [EJEMPLO_RUTEO]})

    depot: GeoPoint
    # El solver corre dentro del pedido: con 100 paradas tarda hasta unos 4 s, y con 200
    # en una sola ruta, más de 60 s. Si se acelera el 2-opt, este tope se puede subir.
    stops: list[Stop] = Field(..., min_length=1, max_length=100)
    vehicles: list[Vehicle] = Field(..., min_length=1, max_length=100)

    @model_validator(mode="after")
    def _ids_unicos(self) -> "RoutingRequest":
        stop_ids = [s.stop_id for s in self.stops]
        if len(stop_ids) != len(set(stop_ids)):
            raise ValueError("stop_id duplicado en stops")
        vehicle_ids = [v.vehicle_id for v in self.vehicles]
        if len(vehicle_ids) != len(set(vehicle_ids)):
            raise ValueError("vehicle_id duplicado en vehicles")
        return self


class RouteStop(BaseModel):
    stop_id: str
    sequence: int
    arrival_min: float = Field(description="Minutos desde el inicio del turno hasta llegar a la parada")
    departure_min: float = Field(description="arrival_min + tiempo de espera por ventana + service_time_min")


class VehicleRoute(BaseModel):
    vehicle_id: str
    stops: list[RouteStop]
    total_distance_km: float
    total_duration_min: float = Field(description="Minutos hasta volver al depósito")
    load_used: float
    capacity: float


class RoutingResponse(BaseModel):
    routes: list[VehicleRoute]
    unassigned_stops: list[str] = Field(
        default_factory=list,
        description="Paradas que no se pudieron asignar a ningún vehículo (capacidad o "
        "ventana horaria insuficientes con la flota disponible)",
    )
