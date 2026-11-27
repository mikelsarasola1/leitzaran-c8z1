"""
Ingeniería de variables hidrológicas compartida entre entrenamiento y predicción
para la cuenca del río Leitzaran (Estación C8Z1, 124 km²).

Garantiza coherencia exacta (sin train/serve skew) en:
- Lags horarios de precipitación (1h, 2h, 3h, 4h, 5h, 6h, 12h, 24h)
- Saturación previa del suelo (3d, 7d, 15d + índice API exponencial)
- Efecto orográfico de viento N/NW (máximo en torno a 335°)
- Retención nival / cota de nieve (< 1.5 °C en cabecera / cotas altas 900 m)
- Dinámica de caudal base y tasa de variación (recesión vs rama ascendente)
- Estacionalidad cíclica
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    ALTITUD_CABECERA_ALTA_M,
    GRADIENTE_TERMICO_C_POR_100M,
    PUNTOS_METEO,
    TEMP_UMBRAL_NIEVE_C,
)

LAGS_LLUVIA_H = [1, 2, 3, 4, 5, 6, 12, 24]
LAGS_CAUDAL_H = [1, 2, 3, 6, 12, 24]


def calcular_score_viento_nnw(wind_dir_deg: pd.Series | np.ndarray) -> np.ndarray:
    """
    Devuelve un factor en [0, 1] que cuantifica la componente Norte / Noroeste.
    Máximo (1.0) en 335° (NNW), alto entre WNW (290°) y NNE (20°), 0 en componente Sur.
    """
    rad = np.deg2rad(np.asarray(wind_dir_deg, dtype=float) - 335.0)
    return np.clip(np.cos(rad), 0.0, 1.0)


def estimar_temperatura_cota_alta(temp_leitza_c: pd.Series | np.ndarray) -> np.ndarray:
    """Estima la temperatura a ~900 m a partir de Leitza (475 m) con gradiente estándar."""
    delta_m = ALTITUD_CABECERA_ALTA_M - PUNTOS_METEO["leitza"]["altitud_m"]
    caida_c = (delta_m / 100.0) * GRADIENTE_TERMICO_C_POR_100M
    return np.asarray(temp_leitza_c, dtype=float) - caida_c


def calcular_fraccion_liquida(
    temp_leitza_c: np.ndarray,
    snowfall_cm: np.ndarray,
) -> np.ndarray:
    """
    Fracción de la precipitación en cabecera que cae en forma líquida
    (disponible para escorrentía inmediata) vs retenida como nieve.
    Considera tanto Leitza (475 m) como las cotas altas (800-1000 m).
    """
    temp_alta = estimar_temperatura_cota_alta(temp_leitza_c)

    # Transición suave en Leitza (entre 0.5°C y 2.5°C) y en cotas altas
    frac_media = np.clip((temp_leitza_c - (TEMP_UMBRAL_NIEVE_C - 1.0)) / 2.0, 0.0, 1.0)
    frac_alta = np.clip((temp_alta - (TEMP_UMBRAL_NIEVE_C - 1.0)) / 2.0, 0.0, 1.0)

    # 60% cuenca media/baja, 40% cotas altas (>750m)
    frac = 0.60 * frac_media + 0.40 * frac_alta

    # Si el modelo meteo ya reporta snowfall significativa (>0.3 cm/h), penalizamos aún más
    penalizacion_nieve = np.clip(1.0 - 0.35 * np.asarray(snowfall_cm, dtype=float), 0.15, 1.0)
    return np.clip(frac * penalizacion_nieve, 0.05, 1.0)


def calcular_api_suelo(lluvia_efectiva: np.ndarray, k_decay_hora: float = 0.9935) -> np.ndarray:
    """
    Antecedent Precipitation Index (API) horario con decaimiento exponencial.
    Con k=0.9935 por hora, la semivida de humedad del suelo es ~4.4 días.
    """
    n = len(lluvia_efectiva)
    api = np.zeros(n, dtype=float)
    val = 0.0
    for i in range(n):
        val = val * k_decay_hora + float(lluvia_efectiva[i])
        api[i] = val
    return api


def simular_manto_y_deshielo(
    lluvia_bruta: np.ndarray,
    frac_liquida: np.ndarray,
    temp_leitza_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Lleva un balance sencillo de nieve retenida en cuenca alta (SWE en mm)
    y calcula el aporte por deshielo cuando sube la temperatura por encima de 2°C.
    """
    n = len(lluvia_bruta)
    swe = np.zeros(n, dtype=float)
    deshielo = np.zeros(n, dtype=float)
    acum_nieve = 0.0

    for i in range(n):
        nieve_nueva = max(0.0, float(lluvia_bruta[i]) * (1.0 - float(frac_liquida[i])))
        acum_nieve += nieve_nueva

        # Fusión grado-hora si temp en Leitza > 2.0 °C (o ~0°C arriba con radiación/lluvia)
        temp_fusion = max(0.0, float(temp_leitza_c[i]) - 2.0)
        if acum_nieve > 0.0 and temp_fusion > 0.0:
            # Tasa de fusión acelerada si además llueve (rain-on-snow)
            tasa_mm_h = (0.18 + 0.03 * float(lluvia_bruta[i])) * temp_fusion
            fundido = min(acum_nieve, tasa_mm_h)
            acum_nieve -= fundido
            deshielo[i] = fundido
        swe[i] = acum_nieve

    return swe, deshielo


def preparar_variables_meteo(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula todas las variables exógenas (meteorología, saturación, viento, nieve,
    lags de lluvia y estacionalidad) a partir de un DataFrame horario ordenado.

    Columnas esperadas en df:
      - timestamp (datetime)
      - precip_leitza_mm
      - precip_berastegi_mm (opcional; si falta se usa precip_leitza_mm * 0.90)
      - temp_leitza_c
      - wind_dir_deg
      - snowfall_cm (opcional; por defecto 0.0)
    """
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out = out.sort_values("timestamp").reset_index(drop=True)

    p_leitza = out["precip_leitza_mm"].fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
    if "precip_berastegi_mm" in out.columns:
        p_berastegi = out["precip_berastegi_mm"].fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
    else:
        p_berastegi = p_leitza * 0.90
        out["precip_berastegi_mm"] = p_berastegi

    temp_leitza = out["temp_leitza_c"].ffill().bfill().fillna(10.0).to_numpy(dtype=float)
    wind_dir = out["wind_dir_deg"].ffill().bfill().fillna(315.0).to_numpy(dtype=float)
    if "snowfall_cm" in out.columns:
        snowfall = out["snowfall_cm"].fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
    else:
        snowfall = np.zeros(len(out), dtype=float)
        out["snowfall_cm"] = snowfall

    # Precipitación media ponderada de la cuenca
    w_l = PUNTOS_METEO["leitza"]["peso_cuenca"]
    w_b = PUNTOS_METEO["berastegi"]["peso_cuenca"]
    p_cuenca = w_l * p_leitza + w_b * p_berastegi
    out["precip_cuenca_mm"] = p_cuenca

    # Viento y efecto orográfico N/NW
    out["wind_dir_sin"] = np.sin(np.deg2rad(wind_dir))
    out["wind_dir_cos"] = np.cos(np.deg2rad(wind_dir))
    nnw_score = calcular_score_viento_nnw(wind_dir)
    out["viento_nnw_score"] = nnw_score

    # Nieve, temperatura en cota alta y lluvia líquida efectiva + deshielo
    out["temp_cota_alta_c"] = estimar_temperatura_cota_alta(temp_leitza)
    frac_liq = calcular_fraccion_liquida(temp_leitza, snowfall)
    out["fraccion_liquida"] = frac_liq
    swe, deshielo = simular_manto_y_deshielo(p_cuenca, frac_liq, temp_leitza)
    out["manto_nival_mm"] = swe
    out["deshielo_mm"] = deshielo

    # Aporte hídrico líquido real (lluvia líquida + deshielo)
    lluvia_efectiva = p_cuenca * frac_liq + deshielo
    out["lluvia_efectiva_mm"] = lluvia_efectiva
    out["lluvia_x_nnw"] = lluvia_efectiva * nnw_score

    # Lags horarios de precipitación (tiempo de concentración 3-6h)
    s_efectiva = pd.Series(lluvia_efectiva)
    s_leitza = pd.Series(p_leitza)
    s_nnw = pd.Series(out["lluvia_x_nnw"])

    for lag in LAGS_LLUVIA_H:
        out[f"lluvia_ef_lag_{lag}h"] = s_efectiva.shift(lag).fillna(0.0)
        out[f"lluvia_leitza_lag_{lag}h"] = s_leitza.shift(lag).fillna(0.0)

    # Acumulados en ventanas de respuesta rápida (torrencialidad)
    for win in (3, 6, 12, 24):
        out[f"lluvia_acum_{win}h"] = s_efectiva.rolling(win, min_periods=1).sum()
        out[f"lluvia_nnw_acum_{win}h"] = s_nnw.rolling(win, min_periods=1).sum()

    # Acumulado centrado en ventana óptima de concentración [t-6h .. t-2h]
    out["lluvia_ventana_tc_3_6h"] = (
        s_efectiva.shift(2).fillna(0.0)
        + s_efectiva.shift(3).fillna(0.0)
        + s_efectiva.shift(4).fillna(0.0)
        + s_efectiva.shift(5).fillna(0.0)
        + s_efectiva.shift(6).fillna(0.0)
    )

    # Saturación previa del suelo: 3d (72h), 7d (168h), 15d (360h) + API exponencial
    out["saturacion_3d_mm"] = s_efectiva.rolling(72, min_periods=1).sum()
    out["saturacion_7d_mm"] = s_efectiva.rolling(168, min_periods=1).sum()
    out["saturacion_15d_mm"] = s_efectiva.rolling(360, min_periods=1).sum()
    out["api_suelo"] = calcular_api_suelo(lluvia_efectiva)

    # Interacción física clave: lluvia de respuesta rápida x estado de saturación del suelo
    out["escorrentia_potencial_6h"] = out["lluvia_acum_6h"] * np.log1p(out["saturacion_7d_mm"] / 15.0)
    out["escorrentia_potencial_tc"] = out["lluvia_ventana_tc_3_6h"] * np.log1p(out["api_suelo"] / 10.0)
    out["escorrentia_orografica_6h"] = out["lluvia_nnw_acum_6h"] * np.log1p(out["saturacion_7d_mm"] / 15.0)

    # Estacionalidad cíclica
    ts = out["timestamp"]
    mes = ts.dt.month.to_numpy(dtype=float)
    hora = ts.dt.hour.to_numpy(dtype=float)
    doy = ts.dt.dayofyear.to_numpy(dtype=float)

    out["mes_sin"] = np.sin(2.0 * np.pi * mes / 12.0)
    out["mes_cos"] = np.cos(2.0 * np.pi * mes / 12.0)
    out["hora_sin"] = np.sin(2.0 * np.pi * hora / 24.0)
    out["hora_cos"] = np.cos(2.0 * np.pi * hora / 24.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    return out


def agregar_variables_caudal(df: pd.DataFrame, col_caudal: str = "caudal_m3s") -> pd.DataFrame:
    """
    Añade lags de caudal y derivadas (tasa de variación / curva de recesión)
    para entrenamiento paso-a-paso (predicción de Q(t) a partir de Q(t-1..t-24) y meteo).
    """
    out = df.copy()
    q = out[col_caudal].astype(float)

    for lag in LAGS_CAUDAL_H:
        out[f"caudal_lag_{lag}h"] = q.shift(lag)

    out["log_caudal_lag_1h"] = np.log1p(out["caudal_lag_1h"].clip(lower=0.0))
    out["dQ_1h"] = out["caudal_lag_1h"] - out["caudal_lag_2h"]
    out["dQ_3h"] = out["caudal_lag_1h"] - out["caudal_lag_3h"]
    out["dQ_6h"] = out["caudal_lag_1h"] - out["caudal_lag_6h"]
    out["ratio_Q_1h_6h"] = (out["caudal_lag_1h"] + 0.5) / (out["caudal_lag_6h"] + 0.5)
    out["ratio_Q_1h_24h"] = (out["caudal_lag_1h"] + 0.5) / (out["caudal_lag_24h"] + 0.5)
    return out


def obtener_columnas_features() -> list[str]:
    """Lista exacta y ordenada de columnas predictoras usadas por el modelo."""
    cols = [
        # Estado del río (caudal base y tasa de variación)
        "caudal_lag_1h",
        "caudal_lag_2h",
        "caudal_lag_3h",
        "caudal_lag_6h",
        "caudal_lag_12h",
        "caudal_lag_24h",
        "log_caudal_lag_1h",
        "dQ_1h",
        "dQ_3h",
        "dQ_6h",
        "ratio_Q_1h_6h",
        "ratio_Q_1h_24h",
        # Precipitación actual y cota de nieve
        "precip_leitza_mm",
        "precip_berastegi_mm",
        "precip_cuenca_mm",
        "lluvia_efectiva_mm",
        "deshielo_mm",
        "manto_nival_mm",
        "temp_leitza_c",
        "temp_cota_alta_c",
        "fraccion_liquida",
        "snowfall_cm",
        # Viento y efecto orográfico N/NW
        "wind_dir_sin",
        "wind_dir_cos",
        "viento_nnw_score",
        "lluvia_x_nnw",
        # Ventanas de concentración y saturación previa
        "lluvia_acum_3h",
        "lluvia_acum_6h",
        "lluvia_acum_12h",
        "lluvia_acum_24h",
        "lluvia_nnw_acum_3h",
        "lluvia_nnw_acum_6h",
        "lluvia_nnw_acum_12h",
        "lluvia_nnw_acum_24h",
        "lluvia_ventana_tc_3_6h",
        "saturacion_3d_mm",
        "saturacion_7d_mm",
        "saturacion_15d_mm",
        "api_suelo",
        "escorrentia_potencial_6h",
        "escorrentia_potencial_tc",
        "escorrentia_orografica_6h",
        # Estacionalidad
        "mes_sin",
        "mes_cos",
        "hora_sin",
        "hora_cos",
        "doy_sin",
        "doy_cos",
    ]
    for lag in LAGS_LLUVIA_H:
        cols.append(f"lluvia_ef_lag_{lag}h")
        cols.append(f"lluvia_leitza_lag_{lag}h")
    return cols


def construir_vector_paso_recursivo(
    meteo_row: dict,
    historial_q: list[float],
    feature_cols: list[str],
) -> np.ndarray:
    """
    Construye el vector de features para la hora t a partir de:
      - meteo_row: diccionario con las columnas meteorológicas de la hora t
      - historial_q: lista con al menos los últimos 24 caudales [..., Q(t-2), Q(t-1)]
    """
    q_lag1 = float(historial_q[-1])
    q_lag2 = float(historial_q[-2]) if len(historial_q) >= 2 else q_lag1
    q_lag3 = float(historial_q[-3]) if len(historial_q) >= 3 else q_lag2
    q_lag6 = float(historial_q[-6]) if len(historial_q) >= 6 else q_lag3
    q_lag12 = float(historial_q[-12]) if len(historial_q) >= 12 else q_lag6
    q_lag24 = float(historial_q[-24]) if len(historial_q) >= 24 else q_lag12

    fila = dict(meteo_row)
    fila["caudal_lag_1h"] = q_lag1
    fila["caudal_lag_2h"] = q_lag2
    fila["caudal_lag_3h"] = q_lag3
    fila["caudal_lag_6h"] = q_lag6
    fila["caudal_lag_12h"] = q_lag12
    fila["caudal_lag_24h"] = q_lag24
    fila["log_caudal_lag_1h"] = float(np.log1p(max(q_lag1, 0.0)))
    fila["dQ_1h"] = q_lag1 - q_lag2
    fila["dQ_3h"] = q_lag1 - q_lag3
    fila["dQ_6h"] = q_lag1 - q_lag6
    fila["ratio_Q_1h_6h"] = (q_lag1 + 0.5) / (q_lag6 + 0.5)
    fila["ratio_Q_1h_24h"] = (q_lag1 + 0.5) / (q_lag24 + 0.5)

    return np.array([float(fila[c]) for c in feature_cols], dtype=float)
