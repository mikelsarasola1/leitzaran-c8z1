"""
Configuración física, geográfica, proveedores meteorológicos y rutas del sistema
predictivo para el río Leitzaran — Estación de aforo C8Z1 (DFG - Gipuzkoa).
"""
from pathlib import Path

# Rutas del proyecto
BASE_DIR = Path(__file__).resolve().parent
DATOS_DIR = BASE_DIR / "datos_historicos"
MODELOS_DIR = BASE_DIR / "modelos"
HISTORIAL_DIR = BASE_DIR / "historial_predicciones"

DATASET_MAESTRO_PARQUET = DATOS_DIR / "dataset_maestro_leitzaran.parquet"
DATASET_MAESTRO_CSV = DATOS_DIR / "dataset_maestro_leitzaran.csv"
CAUDAL_DIARIO_REAL_CSV = DATOS_DIR / "c8z1_caudal_diario_2010_2025.csv"
METEO_HIST_CACHE_PARQUET = DATOS_DIR / "meteo_historica_openmeteo_cache.parquet"

MODELO_PKL = MODELOS_DIR / "modelo_leitzaran.pkl"
METRICAS_JSON = MODELOS_DIR / "metricas_entrenamiento.json"

LOG_PREDICCIONES_CSV = HISTORIAL_DIR / "log_predicciones.csv"
LOG_PROVEEDORES_CSV = HISTORIAL_DIR / "log_proveedores_meteo.csv"
OBS_REALES_CSV = HISTORIAL_DIR / "observaciones_reales.csv"
CALIBRACION_JSON = HISTORIAL_DIR / "estado_calibracion.json"
PESOS_PROVEEDORES_JSON = HISTORIAL_DIR / "pesos_proveedores_meteo.json"
AUDITORIA_ERRORES_JSON = HISTORIAL_DIR / "auditoria_errores.json"
DIARIO_AUDITORIA_CSV = HISTORIAL_DIR / "diario_auditoria_diaria.csv"
INFORME_MEJORA_MD = HISTORIAL_DIR / "informe_mejora_leitzaran.md"
ULTIMA_PREDICCION_CSV = HISTORIAL_DIR / "ultima_prediccion_72h.csv"
DASHBOARD_HTML = BASE_DIR / "dashboard_leitzaran.html"

# Parámetros hidrológicos de la cuenca del Leitzaran (C8Z1)
CUENCA_NOMBRE = "Río Leitzaran - Estación C8Z1 (DFG)"
SUPERFICIE_KM2 = 124.0
UMBRAL_KAYAK_M3S = 10.0  # Umbral mínimo navegable en kayak (m³/s)
HORIZONTE_HORAS = 72
TIEMPO_CONCENTRACION_H = (3, 6)  # Rango típico 3-6h cabecera -> C8Z1

# Coordenadas clave (WGS84)
PUNTOS_METEO = {
    "leitza": {
        "nombre": "Leitza (Cabecera)",
        "lat": 43.078,
        "lon": -1.915,
        "altitud_m": 475,
        "peso_cuenca": 0.65,
    },
    "berastegi": {
        "nombre": "Berastegi (Tramo medio)",
        "lat": 43.124,
        "lon": -1.979,
        "altitud_m": 400,
        "peso_cuenca": 0.35,
    },
}

# Parámetros físicos nieve / orografía
ALTITUD_CABECERA_ALTA_M = 900.0  # Cotas altas de la cuenca (800-1000 m)
GRADIENTE_TERMICO_C_POR_100M = 0.65
TEMP_UMBRAL_NIEVE_C = 1.5  # Por debajo, la precipitación queda retenida en nieve

# 5 Proveedores Meteorológicos Independientes (5 agencias nacionales/internacionales)
# Los pesos iniciales priorizan mayor resolución orográfica en cabecera del Leitzaran
# y se autocalibran dinámicamente en `auditar_errores.py` por régimen de viento.
PROVEEDORES_METEO = [
    {
        "id": "meteofrance_arome",
        "nombre": "Météo-France (AROME HD 1.3km + ARPEGE)",
        "agencia": "Météo-France",
        "tipo": "open_meteo_combo",
        "modelo_primario": "meteofrance_arome_france_hd",
        "modelo_extension": "meteofrance_seamless",
        "resolucion": "1.3 km (0–47h) / 10 km (48–72h)",
        "peso_inicial": 0.30,
        "color": "#0A9396",
    },
    {
        "id": "dwd_icon_eu",
        "nombre": "DWD Alemania (ICON-EU 7km)",
        "agencia": "Deutscher Wetterdienst (DWD)",
        "tipo": "open_meteo",
        "modelo_primario": "icon_eu",
        "modelo_extension": None,
        "resolucion": "7 km (0–72h)",
        "peso_inicial": 0.22,
        "color": "#0284C7",
    },
    {
        "id": "ecmwf_ifs",
        "nombre": "ECMWF Europa (IFS HRES)",
        "agencia": "ECMWF",
        "tipo": "open_meteo",
        "modelo_primario": "ecmwf_ifs025",
        "modelo_extension": None,
        "resolucion": "~9–25 km (0–72h)",
        "peso_inicial": 0.18,
        "color": "#7C3AED",
    },
    {
        "id": "ukmo_unified",
        "nombre": "UK Met Office (Unified Model)",
        "agencia": "UK Met Office",
        "tipo": "open_meteo",
        "modelo_primario": "ukmo_seamless",
        "modelo_extension": None,
        "resolucion": "2–10 km (0–72h)",
        "peso_inicial": 0.16,
        "color": "#D97706",
    },
    {
        "id": "met_norway",
        "nombre": "MET Norway (API Oficial directa)",
        "agencia": "Norwegian Meteorological Institute",
        "tipo": "met_no_direct",
        "modelo_primario": "locationforecast_2.0",
        "modelo_extension": None,
        "resolucion": "Post-procesado MEPS/ECMWF (API directa api.met.no)",
        "peso_inicial": 0.14,
        "color": "#10B981",
    },
]

# Endpoints externos
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
MET_NORWAY_URL = "https://api.met.no/weatherapi/locationforecast/2.0/compact"
MET_NORWAY_USER_AGENT = "LeitzaranCaudalPredictor/2.0 (estacion-C8Z1-hidrologia-local)"

# Portal tiempo real Diputación Foral de Gipuzkoa — Estación C8Z1 (LEITZARAN)
DFG_URL_TIEMPO_REAL = (
    "https://www.gipuzkoa.eus/es/web/obrahidraulikoak/hidrologia-y-calidad/datos-en-tiempo-real"
)
DFG_PORTLET_ID = (
    "doa_kontsultak_ur_instalazioak_Doa_kontsultak_ur_instalazioakPortlet_INSTANCE_0GhC6J69712o"
)

TIMEZONE = "Europe/Madrid"


def asegurar_directorios() -> None:
    """Crea las carpetas de trabajo si no existen."""
    for carpeta in (DATOS_DIR, MODELOS_DIR, HISTORIAL_DIR):
        carpeta.mkdir(parents=True, exist_ok=True)
