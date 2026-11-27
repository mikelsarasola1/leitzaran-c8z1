"""
Análisis espacial por laderas/subcuencas del río Leitzaran (124 km² -> Estación C8Z1).

Define la cartografía real de la divisoria de aguas (crestas que vierten al Leitzaran),
el cauce principal + afluentes y las 4 grandes laderas/subcuencas hidrológicas:
  1. Cabecera Sur (Leitza · Areso · Kornieta)     — 38% área · Tc 4.5–6.0 h · 475–1.050 m
  2. Ladera Este  (Mandoegi · Urepel · Adarra)    — 28% área · Tc 2.5–4.0 h · 500–1.056 m (máx. orografía N/NW)
  3. Ladera Oeste (Berastegi · Ipuliño · Belabieta)— 22% área · Tc 2.0–3.5 h · 400–938 m
  4. Tramo Bajo   (Otieta · Belkoain · C8Z1)      — 12% área · Tc 0.5–1.5 h · 48–600 m

Incluye:
  - Descarga en vivo (72h) de precipitación y temperatura por cada ladera (Open-Meteo)
  - Descomposición horaria del aporte de cada ladera al caudal previsto en C8Z1
  - Simulador interactivo "What-If": cómo responde el río según en qué ladera llueva
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests

from config import (
    HISTORIAL_DIR,
    HORIZONTE_HORAS,
    OPEN_METEO_FORECAST_URL,
    TIMEZONE,
    UMBRAL_KAYAK_M3S,
    asegurar_directorios,
)
from features import calcular_score_viento_nnw

CACHE_LADERAS_CSV = HISTORIAL_DIR / "lluvia_4_laderas_72h.csv"

# Estación de aforo C8Z1 (coordenadas oficiales DFG)
ESTACION_C8Z1 = {
    "codigo": "C8Z1",
    "nombre": "Estación C8Z1 · Leitzaran (Andoain)",
    "lat": 43.2090,
    "lon": -2.0156,
    "altitud_m": 48,
}

# Cauce principal del río Leitzaran (Cabecera Leitza -> Plazaola -> Otieta -> C8Z1)
CAUCE_PRINCIPAL = [
    (43.058, -1.902),  # Nacimiento cabecera (Kornieta / Ireber)
    (43.078, -1.915),  # Leitza
    (43.098, -1.926),  # Salida valle de Leitza
    (43.118, -1.936),  # Tramo Plazaola sur
    (43.138, -1.946),  # Plazaola / Ameraun
    (43.158, -1.964),  # Olloki / unión afluentes Berastegi-Urto
    (43.175, -1.982),  # Garganta media Leitzaran
    (43.189, -1.997),  # Otieta
    (43.209, -2.016),  # Estación C8Z1 (Andoain)
]

# Principales afluentes que drenan las laderas al cauce principal
AFLUENTES = [
    {
        "nombre": "Regata de Urto / Mandoegi (Ladera Este)",
        "puntos": [(43.146, -1.910), (43.152, -1.935), (43.158, -1.964)],
    },
    {
        "nombre": "Regata de Berastegi / Zelai (Ladera Oeste)",
        "puntos": [(43.124, -1.985), (43.142, -1.976), (43.158, -1.964)],
    },
    {
        "nombre": "Arroyo de Areso (Cabecera Sur-Oeste)",
        "puntos": [(43.082, -1.954), (43.088, -1.935), (43.098, -1.926)],
    },
    {
        "nombre": "Regata de Urdallue / Elduain (Ladera Oeste)",
        "puntos": [(43.156, -2.005), (43.168, -1.992), (43.175, -1.982)],
    },
]

# Línea perimetral de divisoria de aguas (crestas reales que vierten al Leitzaran)
DIVISORIA_CUENCA = [
    (43.209, -2.016),  # C8Z1 Andoain (cierre de cuenca)
    (43.210, -1.992),  # Ladera norte Belkoain-Buruntza
    (43.205, -1.964),  # Adarra (817 m)
    (43.192, -1.954),  # Aballarri / Onddi
    (43.175, -1.934),  # Zaburu
    (43.149, -1.906),  # Mandoegi (1.046 m)
    (43.133, -1.892),  # Urepel (1.056 m)
    (43.105, -1.880),  # Altzadi / collado Ezkurra
    (43.076, -1.874),  # Cresta este de Leitza
    (43.056, -1.882),  # Kornieta (1.058 m)
    (43.046, -1.908),  # Ireber (1.202 m)
    (43.055, -1.940),  # Uitzi / puerto
    (43.074, -1.968),  # Gorriti
    (43.092, -1.984),  # Areso / Alto oeste
    (43.112, -2.004),  # San Lorenzo / Berastegi sur
    (43.135, -2.018),  # Ipuliño (938 m)
    (43.166, -2.023),  # Belabieta (699 m)
    (43.188, -2.024),  # Oindolar / Belkoain oeste
    (43.209, -2.016),  # Cierre en C8Z1
]

# Definición hidrológica y poligonal de las 4 laderas/subcuencas que alimentan el Leitzaran
LADERAS_LEITZARAN = [
    {
        "id": "cabecera_sur",
        "nombre": "Cabecera Sur (Leitza · Areso · Kornieta)",
        "nombre_corto": "Cabecera Leitza (Sur)",
        "lat": 43.078,
        "lon": -1.915,
        "altitud_media_m": 690,
        "peso_area": 0.38,
        "area_km2": 47.1,
        "tc_horas": 5.2,
        "tc_rango": "4,5 – 6,0 h",
        "factor_orografico_nnw": 1.28,
        "color": "#0A9396",
        "fill_rgba": "rgba(10, 147, 150, 0.24)",
        "papel_hidrologico": (
            "Motor principal de volumen: al ser la subcuenca más grande y alejada, su lluvia tarda 4,5–6h en llegar "
            "a C8Z1 y es la que sostiene las ventanas largas de kayak (>12h). Muy sensible a cota de nieve (<1,5 °C)."
        ),
        "poligono": [
            (43.118, -1.936),
            (43.105, -1.880),
            (43.076, -1.874),
            (43.056, -1.882),
            (43.046, -1.908),
            (43.055, -1.940),
            (43.074, -1.968),
            (43.092, -1.984),
            (43.112, -1.970),
            (43.118, -1.936),
        ],
    },
    {
        "id": "ladera_este",
        "nombre": "Ladera Este (Mandoegi · Urepel · Adarra)",
        "nombre_corto": "Ladera Este (Mandoegi)",
        "lat": 43.152,
        "lon": -1.928,
        "altitud_media_m": 760,
        "peso_area": 0.28,
        "area_km2": 34.7,
        "tc_horas": 3.3,
        "tc_rango": "2,5 – 4,0 h",
        "factor_orografico_nnw": 1.45,
        "color": "#0284C7",
        "fill_rgba": "rgba(2, 132, 199, 0.24)",
        "papel_hidrologico": (
            "Gran muralla orográfica frente a vientos del Norte/Noroeste (N/NW): las nubes chocan contra Mandoegi–Urepel "
            "descargando mucha más lluvia real. Pendientes muy fuertes que disparan el pico en apenas 3 horas."
        ),
        "poligono": [
            (43.189, -1.997),
            (43.205, -1.964),
            (43.192, -1.954),
            (43.175, -1.934),
            (43.149, -1.906),
            (43.133, -1.892),
            (43.105, -1.880),
            (43.118, -1.936),
            (43.138, -1.946),
            (43.158, -1.964),
            (43.175, -1.982),
            (43.189, -1.997),
        ],
    },
    {
        "id": "ladera_oeste",
        "nombre": "Ladera Oeste (Berastegi · Ipuliño · Belabieta)",
        "nombre_corto": "Ladera Oeste (Berastegi)",
        "lat": 43.136,
        "lon": -1.988,
        "altitud_media_m": 580,
        "peso_area": 0.22,
        "area_km2": 27.3,
        "tc_horas": 2.7,
        "tc_rango": "2,0 – 3,5 h",
        "factor_orografico_nnw": 1.18,
        "color": "#6366F1",
        "fill_rgba": "rgba(99, 102, 241, 0.22)",
        "papel_hidrologico": (
            "Afluentes cortos y rápidos (Zelai/Urdallue) muy reactivos a borrascas de Oeste/Noroeste. "
            "Cuando llueve a la vez aquí y en Leitza, su pico llega antes y prepara el cauce para la onda principal."
        ),
        "poligono": [
            (43.189, -1.997),
            (43.175, -1.982),
            (43.158, -1.964),
            (43.138, -1.946),
            (43.118, -1.936),
            (43.112, -1.970),
            (43.092, -1.984),
            (43.112, -2.004),
            (43.135, -2.018),
            (43.166, -2.023),
            (43.188, -2.024),
            (43.189, -1.997),
        ],
    },
    {
        "id": "tramo_bajo",
        "nombre": "Tramo Bajo (Otieta · Belkoain · C8Z1)",
        "nombre_corto": "Tramo Bajo (Otieta)",
        "lat": 43.196,
        "lon": -2.002,
        "altitud_media_m": 280,
        "peso_area": 0.12,
        "area_km2": 14.9,
        "tc_horas": 1.0,
        "tc_rango": "0,5 – 1,5 h",
        "factor_orografico_nnw": 1.10,
        "color": "#10B981",
        "fill_rgba": "rgba(16, 185, 129, 0.24)",
        "papel_hidrologico": (
            "Respuesta casi inmediata (<1,5h) en el aforo C8Z1: provoca un repunte inicial rápido al empezar el frente, "
            "pero por sí sola rara vez sostiene el caudal por encima de 10 m³/s si no llueve también en cabecera."
        ),
        "poligono": [
            (43.209, -2.016),
            (43.210, -1.992),
            (43.205, -1.964),
            (43.189, -1.997),
            (43.188, -2.024),
            (43.209, -2.016),
        ],
    },
]


def _kernel_nash_ladera(tc_horas: float, longitud: int = 18) -> np.ndarray:
    """Hidrograma unitario suave (Gamma/Nash) centrado en el tiempo de concentración Tc de la ladera."""
    t = np.arange(longitud, dtype=float)
    # Forma Gamma: pico alrededor de tc_horas
    k = max(1.2, tc_horas / 1.8)
    theta = max(0.55, tc_horas / max(k - 0.3, 0.6))
    w = (np.maximum(t + 0.35, 0.05) ** (k - 1.0)) * np.exp(-t / theta)
    w = w / max(float(np.sum(w)), 1e-9)
    return w


def obtener_lluvia_4_laderas(
    df_pred_ref: pd.DataFrame | None = None,
    forzar_descarga: bool = False,
) -> pd.DataFrame:
    """
    Obtiene la previsión horaria de lluvia, temperatura y viento para los 4 centroides
    de las laderas del Leitzaran (72h). Usa caché local reciente (<2h) para que el
    dashboard cargue al instante, y si falla internet interpola coherentemente desde df_pred_ref.
    """
    asegurar_directorios()
    if not forzar_descarga and CACHE_LADERAS_CSV.exists():
        try:
            edad_s = (pd.Timestamp.now() - pd.Timestamp.fromtimestamp(CACHE_LADERAS_CSV.stat().st_mtime)).total_seconds()
            if edad_s < 7200:
                df_c = pd.read_csv(CACHE_LADERAS_CSV, parse_dates=["timestamp"])
                if len(df_c) >= 24:
                    return df_c
        except Exception:
            pass

    try:
        df_base = None
        for lad in LADERAS_LEITZARAN:
            lid = lad["id"]
            params = {
                "latitude": lad["lat"],
                "longitude": lad["lon"],
                "hourly": "precipitation,temperature_2m,wind_direction_10m",
                "forecast_days": 4,
                "timezone": TIMEZONE,
            }
            resp = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=12)
            resp.raise_for_status()
            h = resp.json()["hourly"]
            sub = pd.DataFrame(
                {
                    "timestamp": pd.to_datetime(h["time"]),
                    f"precip_{lid}": pd.to_numeric(h["precipitation"], errors="coerce").fillna(0.0),
                    f"temp_{lid}": pd.to_numeric(h["temperature_2m"], errors="coerce").fillna(10.0),
                    f"wind_{lid}": pd.to_numeric(h["wind_direction_10m"], errors="coerce").fillna(315.0),
                }
            )
            df_base = sub if df_base is None else df_base.merge(sub, on="timestamp", how="inner")

        ahora = pd.Timestamp.now().floor("h")
        if df_pred_ref is not None and "target_timestamp" in df_pred_ref.columns and len(df_pred_ref) > 0:
            ts_ini = pd.to_datetime(df_pred_ref["target_timestamp"]).min()
            ts_fin = pd.to_datetime(df_pred_ref["target_timestamp"]).max()
            df_base = df_base[(df_base["timestamp"] >= ts_ini) & (df_base["timestamp"] <= ts_fin)].copy()
        else:
            df_base = df_base[df_base["timestamp"] > ahora].head(HORIZONTE_HORAS).copy()

        df_base = df_base.sort_values("timestamp").reset_index(drop=True)
        if len(df_base) >= 24:
            df_base.to_csv(CACHE_LADERAS_CSV, index=False)
            return df_base
    except Exception:
        pass

    # Respaldo físico coherente a partir de la previsión principal (Leitza + Berastegi)
    if df_pred_ref is not None and len(df_pred_ref) > 0:
        p_l = df_pred_ref["precip_leitza_mm"].fillna(0.0).to_numpy(dtype=float)
        p_b = df_pred_ref["precip_berastegi_mm"].fillna(0.0).to_numpy(dtype=float)
        t_l = df_pred_ref["temp_leitza_c"].fillna(10.0).to_numpy(dtype=float)
        w_l = df_pred_ref["wind_dir_deg"].fillna(315.0).to_numpy(dtype=float)
        nnw = calcular_score_viento_nnw(w_l)
        return pd.DataFrame(
            {
                "timestamp": pd.to_datetime(df_pred_ref["target_timestamp"]),
                "precip_cabecera_sur": np.round(p_l, 2),
                "precip_ladera_este": np.round(p_l * (1.02 + 0.18 * nnw), 2),
                "precip_ladera_oeste": np.round(p_b, 2),
                "precip_tramo_bajo": np.round(p_b * 0.85, 2),
                "temp_cabecera_sur": np.round(t_l - 1.2, 1),
                "temp_ladera_este": np.round(t_l - 1.6, 1),
                "temp_ladera_oeste": np.round(t_l - 0.6, 1),
                "temp_tramo_bajo": np.round(t_l + 1.2, 1),
                "wind_cabecera_sur": w_l,
                "wind_ladera_este": w_l,
                "wind_ladera_oeste": w_l,
                "wind_tramo_bajo": w_l,
            }
        )
    return pd.DataFrame()


def calcular_aportes_por_ladera(
    df_pred: pd.DataFrame,
    df_laderas: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict]]:
    """
    Calcula cuánta escorrentía aporta cada una de las 4 laderas al caudal previsto en C8Z1
    hora a hora (respetando Tc de cada ladera, superficie, cota de nieve y efecto N/NW).
    """
    df = pd.merge(
        df_pred[["target_timestamp", "caudal_pred_calibrado", "caudal_q0_inicial", "saturacion_7d_mm"]],
        df_laderas,
        left_on="target_timestamp",
        right_on="timestamp",
        how="inner",
    ).sort_values("target_timestamp").reset_index(drop=True)

    if len(df) == 0:
        return pd.DataFrame(), []

    n = len(df)
    sat_7d = float(df["saturacion_7d_mm"].iloc[0])
    # Coeficiente de escorrentía según saturación previa (0.20 seco -> 0.82 saturado)
    c_esc = float(np.clip(0.20 + 0.62 / (1.0 + np.exp(-(sat_7d - 38.0) / 14.0)), 0.18, 0.85))

    impulsos = {}
    resumen = []
    for lad in LADERAS_LEITZARAN:
        lid = lad["id"]
        p = df[f"precip_{lid}"].fillna(0.0).to_numpy(dtype=float)
        t = df[f"temp_{lid}"].fillna(10.0).to_numpy(dtype=float)
        w = df[f"wind_{lid}"].fillna(315.0).to_numpy(dtype=float)

        nnw = calcular_score_viento_nnw(w)
        # Retención parcial si la temperatura media de la ladera cae cerca de 1.5°C
        frac_liq = np.clip((t - 0.5) / 2.2, 0.10, 1.0)
        p_ef = p * frac_liq * (1.0 + (lad["factor_orografico_nnw"] - 1.0) * nnw)

        uh = _kernel_nash_ladera(lad["tc_horas"], longitud=18)
        rutado = np.convolve(p_ef, uh, mode="full")[:n]

        # Reservorio rápido de escorrentía de esa ladera (ponderado por su superficie)
        q_lad = np.zeros(n, dtype=float)
        val = 0.0
        for i in range(n):
            val = val * 0.87 + rutado[i] * lad["peso_area"] * c_esc * 3.8
            q_lad[i] = val
        impulsos[lid] = q_lad

        resumen.append(
            {
                "id": lid,
                "Ladera / Subcuenca": lad["nombre"],
                "Superficie": f"{lad['area_km2']:.1f} km² ({int(lad['peso_area']*100)}%)",
                "Llegada a C8Z1 (Tc)": lad["tc_rango"],
                "Lluvia 72h (mm)": round(float(np.sum(p)), 1),
                "Temp. media (°C)": round(float(np.mean(t)), 1),
                "Peso en la crecida (%)": 0.0,  # se calcula abajo
                "papel": lad["papel_hidrologico"],
                "color": lad["color"],
            }
        )

    # Descomponer el caudal total previsto en: Caudal Base (recesión de Q0) + Aporte de cada ladera
    q_total = df["caudal_pred_calibrado"].to_numpy(dtype=float)
    q0 = float(df["caudal_q0_inicial"].iloc[0])
    horas = np.arange(1, n + 1, dtype=float)
    q_base_recesion = np.minimum(q_total, np.maximum(0.8, q0 * (0.978 ** horas)))
    exceso_crecida = np.maximum(0.0, q_total - q_base_recesion)

    suma_imp = np.zeros(n, dtype=float)
    for lid in impulsos:
        suma_imp += impulsos[lid]

    df_out = pd.DataFrame({"target_timestamp": df["target_timestamp"], "caudal_base_m3s": np.round(q_base_recesion, 2)})
    total_volumen_laderas = 0.0
    volumen_por_lad = {}
    for lad in LADERAS_LEITZARAN:
        lid = lad["id"]
        frac = np.where(suma_imp > 1e-4, impulsos[lid] / np.maximum(suma_imp, 1e-4), lad["peso_area"])
        aporte = exceso_crecida * frac
        df_out[f"aporte_{lid}_m3s"] = np.round(aporte, 2)
        vol = float(np.sum(aporte))
        volumen_por_lad[lid] = vol
        total_volumen_laderas += vol

    for item in resumen:
        lid = item["id"]
        if total_volumen_laderas > 0.1:
            item["Peso en la crecida (%)"] = round(volumen_por_lad[lid] / total_volumen_laderas * 100.0, 1)
        else:
            item["Peso en la crecida (%)"] = round(
                next(l["peso_area"] for l in LADERAS_LEITZARAN if l["id"] == lid) * 100.0, 1
            )

    return df_out, resumen


def simular_escenario_laderas(
    lluvias_6h_mm: dict[str, float],
    q0_inicial: float = 4.0,
    estado_suelo: str = "Húmedo (otoño/invierno normal)",
    viento_nnw: bool = True,
    horas_sim: int = 36,
) -> pd.DataFrame:
    """
    Simulador físico interactivo ("What-If"):
    Dada una lluvia repartida durante 6 horas en las 4 laderas, calcula la curva horaria
    resultante en C8Z1 y el aporte individual de cada ladera.
    """
    mapa_suelo = {
        "Seco (tras 10+ días sin lluvia)": 0.24,
        "Húmedo (otoño/invierno normal)": 0.52,
        "Muy saturado (tras varias lluvias)": 0.78,
    }
    c_esc = mapa_suelo.get(estado_suelo, 0.52)

    horas = np.arange(0, horas_sim + 1, dtype=int)
    n = len(horas)
    # Caudal base en recesión suave
    q_base = np.maximum(0.8, q0_inicial * (0.980 ** horas))

    # Perfil realista de tormenta de 6h (horas 1..6 con pico central en horas 3-4)
    perfil_6h = np.array([0.10, 0.16, 0.24, 0.24, 0.16, 0.10])

    df_sim = pd.DataFrame({"hora": horas, "caudal_base_m3s": np.round(q_base, 2)})
    q_total = q_base.copy()

    for lad in LADERAS_LEITZARAN:
        lid = lad["id"]
        mm_tot = float(lluvias_6h_mm.get(lid, 0.0))
        serie_p = np.zeros(n, dtype=float)
        if mm_tot > 0:
            serie_p[1:7] = mm_tot * perfil_6h

        # Factor orográfico si entra viento N/NW
        f_oro = lad["factor_orografico_nnw"] if viento_nnw else 1.0
        # Absorción inicial en terreno seco (primeros ~15-25 mm se pierden si está seco)
        if c_esc < 0.30:
            perdida_h = np.minimum(serie_p, 2.2)
            serie_ef = np.maximum(0.0, serie_p - perdida_h) * f_oro
        else:
            serie_ef = serie_p * f_oro

        uh = _kernel_nash_ladera(lad["tc_horas"], longitud=18)
        rutado = np.convolve(serie_ef, uh, mode="full")[:n]

        # Conversión física calibrada a la cuenca del Leitzaran (124 km²):
        # 20-25 mm de lluvia media en 6h sobre suelo húmedo genera picos típicos de 14-22 m³/s
        q_lad = np.zeros(n, dtype=float)
        val = 0.0
        for i in range(n):
            entrada_m3s = rutado[i] * lad["peso_area"] * c_esc * 7.8
            val = val * 0.84 + entrada_m3s * 0.42
            q_lad[i] = val

        df_sim[f"aporte_{lid}_m3s"] = np.round(q_lad, 2)
        q_total += q_lad

    df_sim["caudal_total_m3s"] = np.round(q_total, 2)
    df_sim["supera_10m3s"] = df_sim["caudal_total_m3s"] >= UMBRAL_KAYAK_M3S
    return df_sim
