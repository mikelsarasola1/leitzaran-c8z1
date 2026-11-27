"""
Cliente multi-proveedor de meteorología horaria (5 proveedores / agencias independientes)
para la cuenca del río Leitzaran: Leitza (43.078, -1.915) y Berastegi (43.124, -1.979).

Proveedores integrados:
  1. Météo-France (AROME HD 1.3km 0-47h + ARPEGE 48-72h)
  2. DWD Alemania (ICON-EU 7km)
  3. ECMWF Europa (IFS HRES 0.25°)
  4. UK Met Office Reino Unido (Unified Model)
  5. MET Norway — Instituto Meteorológico de Noruega (API oficial directa api.met.no)

Además:
  - Descarga los 15 días pasados (past_days=15) para saturación real del suelo (3d/7d/15d).
  - Aplica pesos dinámicos aprendidos en `pesos_proveedores_meteo.json` (diferenciando
    viento N/NW vs. otros rumbos) para construir el ensamble ponderado de precipitación.
"""
from __future__ import annotations

import json
from typing import Optional

import numpy as np
import pandas as pd
import requests

from config import (
    MET_NORWAY_URL,
    MET_NORWAY_USER_AGENT,
    OPEN_METEO_FORECAST_URL,
    PESOS_PROVEEDORES_JSON,
    PROVEEDORES_METEO,
    PUNTOS_METEO,
    TIMEZONE,
)
from features import calcular_score_viento_nnw


def cargar_pesos_proveedores() -> dict:
    """
    Carga los pesos dinámicos aprendidos por `auditar_errores.py`.
    Si aún no existe historial de auditoría, devuelve los pesos iniciales de `config.py`.
    """
    pesos_base = {p["id"]: float(p["peso_inicial"]) for p in PROVEEDORES_METEO}
    default = {
        "global": dict(pesos_base),
        "viento_nnw": dict(pesos_base),
        "viento_otro": dict(pesos_base),
        "origen": "pesos_iniciales_por_resolucion",
    }
    if not PESOS_PROVEEDORES_JSON.exists():
        return default
    try:
        data = json.loads(PESOS_PROVEEDORES_JSON.read_text(encoding="utf-8"))
        for clave in ("global", "viento_nnw", "viento_otro"):
            if clave not in data or not isinstance(data[clave], dict):
                data[clave] = dict(pesos_base)
        return data
    except Exception:
        return default


def _consultar_open_meteo(
    lat: float,
    lon: float,
    models: Optional[str] = None,
    past_days: int = 2,
    forecast_days: int = 4,
    timeout: int = 20,
) -> pd.DataFrame:
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "precipitation,temperature_2m,wind_direction_10m,snowfall",
        "past_days": past_days,
        "forecast_days": forecast_days,
        "timezone": TIMEZONE,
    }
    if models:
        params["models"] = models

    resp = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    h = resp.json()["hourly"]
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(h["time"]),
            "precipitation": pd.to_numeric(h.get("precipitation"), errors="coerce"),
            "temperature_2m": pd.to_numeric(h.get("temperature_2m"), errors="coerce"),
            "wind_direction_10m": pd.to_numeric(h.get("wind_direction_10m"), errors="coerce"),
            "snowfall": pd.to_numeric(h.get("snowfall"), errors="coerce"),
        }
    )


def _consultar_met_norway(lat: float, lon: float, timeout: int = 20) -> pd.DataFrame:
    """
    Consulta directamente la API oficial de MET Norway (api.met.no).
    Desagrega los tramos de 6h (a partir de ~+54h) a paso horario uniforme y convierte
    UTC -> Europe/Madrid (naive) para cruzar exactamente con los demás proveedores.
    """
    headers = {"User-Agent": MET_NORWAY_USER_AGENT}
    resp = requests.get(
        MET_NORWAY_URL,
        params={"lat": round(lat, 4), "lon": round(lon, 4)},
        headers=headers,
        timeout=timeout,
    )
    resp.raise_for_status()
    ts_list = resp.json()["properties"]["timeseries"]

    filas = {}
    for item in ts_list:
        ts_utc = pd.Timestamp(item["time"])
        if ts_utc.tzinfo is None:
            ts_utc = ts_utc.tz_localize("UTC")
        ts_local = ts_utc.tz_convert(TIMEZONE).tz_localize(None).floor("h")

        data = item.get("data", {})
        inst = data.get("instant", {}).get("details", {})
        temp = inst.get("air_temperature")
        wind_dir = inst.get("wind_from_direction")

        if "next_1_hours" in data:
            p_val = data["next_1_hours"].get("details", {}).get("precipitation_amount")
            if p_val is not None:
                filas[ts_local] = {
                    "timestamp": ts_local,
                    "precipitation": float(p_val),
                    "temperature_2m": float(temp) if temp is not None else np.nan,
                    "wind_direction_10m": float(wind_dir) if wind_dir is not None else np.nan,
                    "snowfall": np.nan,
                }
        elif "next_6_hours" in data:
            p6 = data["next_6_hours"].get("details", {}).get("precipitation_amount")
            if p6 is not None:
                p_hora = float(p6) / 6.0
                for h_off in range(6):
                    ts_h = ts_local + pd.Timedelta(hours=h_off)
                    if ts_h not in filas:
                        filas[ts_h] = {
                            "timestamp": ts_h,
                            "precipitation": p_hora,
                            "temperature_2m": float(temp) if temp is not None else np.nan,
                            "wind_direction_10m": float(wind_dir) if wind_dir is not None else np.nan,
                            "snowfall": np.nan,
                        }

    if not filas:
        raise ValueError("MET Norway no devolvió pasos horarios de precipitación.")

    df = pd.DataFrame(list(filas.values())).sort_values("timestamp").reset_index(drop=True)
    return df


def _consultar_proveedor_punto(prov: dict, lat: float, lon: float) -> pd.DataFrame:
    """Descarga la serie horaria de un proveedor para un punto geográfico."""
    tipo = prov["tipo"]
    if tipo == "open_meteo":
        return _consultar_open_meteo(lat, lon, models=prov["modelo_primario"], past_days=2, forecast_days=4)

    if tipo == "open_meteo_combo":
        # Primario ultra-alta resolución (ej. AROME HD 0-47h) + extensión seamless (ARPEGE 48-72h)
        df_ext = _consultar_open_meteo(lat, lon, models=prov["modelo_extension"], past_days=2, forecast_days=4)
        try:
            df_pri = _consultar_open_meteo(lat, lon, models=prov["modelo_primario"], past_days=2, forecast_days=3)
            merged = df_ext.merge(
                df_pri.rename(
                    columns={
                        "precipitation": "_p",
                        "temperature_2m": "_t",
                        "wind_direction_10m": "_w",
                        "snowfall": "_s",
                    }
                ),
                on="timestamp",
                how="left",
            )
            merged["precipitation"] = merged["_p"].combine_first(merged["precipitation"])
            merged["temperature_2m"] = merged["_t"].combine_first(merged["temperature_2m"])
            merged["wind_direction_10m"] = merged["_w"].combine_first(merged["wind_direction_10m"])
            merged["snowfall"] = merged["_s"].combine_first(merged["snowfall"])
            return merged[["timestamp", "precipitation", "temperature_2m", "wind_direction_10m", "snowfall"]]
        except Exception:
            return df_ext

    if tipo == "met_no_direct":
        return _consultar_met_norway(lat, lon)

    raise ValueError(f"Tipo de proveedor desconocido: {tipo}")


def obtener_meteo_multi_proveedor() -> tuple[pd.DataFrame, dict]:
    """
    Descarga:
      1) Base continua de 15 días pasados + 4 días futuros (best_match) para saturación
         real del suelo (3d/7d/15d) y variables auxiliares (temperatura/viento/nieve).
      2) Previsión horaria independiente de los 5 proveedores meteorológicos tanto para
         Leitza (cabecera) como para Berastegi (tramo medio).
      3) Construye la serie de consenso ponderado usando los pesos dinámicos por dirección
         de viento (`viento_nnw` vs `viento_otro`).
    """
    l_cfg = PUNTOS_METEO["leitza"]
    b_cfg = PUNTOS_METEO["berastegi"]
    pesos_cfg = cargar_pesos_proveedores()

    # 1) Base 15 días pasados + 4 días futuros (para saturación real de suelo y respaldo)
    df_l_base = _consultar_open_meteo(l_cfg["lat"], l_cfg["lon"], models=None, past_days=15, forecast_days=4)
    df_b_base = _consultar_open_meteo(b_cfg["lat"], b_cfg["lon"], models=None, past_days=15, forecast_days=4)

    base = pd.merge(
        df_l_base.rename(
            columns={
                "precipitation": "precip_leitza_base",
                "temperature_2m": "temp_leitza_c",
                "wind_direction_10m": "wind_dir_deg",
                "snowfall": "snowfall_cm",
            }
        ),
        df_b_base[["timestamp", "precipitation"]].rename(columns={"precipitation": "precip_berastegi_base"}),
        on="timestamp",
        how="inner",
    )

    proveedores_ok = []
    proveedores_fallidos = []

    # 2) Consultar los 5 proveedores independientes
    for prov in PROVEEDORES_METEO:
        pid = prov["id"]
        col_l = f"precip_leitza_{pid}"
        col_b = f"precip_berastegi_{pid}"
        base[col_l] = np.nan
        base[col_b] = np.nan
        try:
            df_l = _consultar_proveedor_punto(prov, l_cfg["lat"], l_cfg["lon"])
            df_b = _consultar_proveedor_punto(prov, b_cfg["lat"], b_cfg["lon"])
            if df_l["precipitation"].notna().sum() < 6:
                raise ValueError("Menos de 6 horas válidas recibidas.")

            base = base.merge(
                df_l[["timestamp", "precipitation", "temperature_2m", "wind_direction_10m", "snowfall"]].rename(
                    columns={
                        "precipitation": f"_pl_{pid}",
                        "temperature_2m": f"_tl_{pid}",
                        "wind_direction_10m": f"_wl_{pid}",
                        "snowfall": f"_sl_{pid}",
                    }
                ),
                on="timestamp",
                how="left",
            )
            base = base.merge(
                df_b[["timestamp", "precipitation"]].rename(columns={"precipitation": f"_pb_{pid}"}),
                on="timestamp",
                how="left",
            )
            base[col_l] = base[f"_pl_{pid}"]
            base[col_b] = base[f"_pb_{pid}"]

            # Priorizar temperatura/viento/nieve de AROME HD / ICON-EU donde estén disponibles
            if pid in ("meteofrance_arome", "dwd_icon_eu"):
                base["temp_leitza_c"] = base[f"_tl_{pid}"].combine_first(base["temp_leitza_c"])
                base["wind_dir_deg"] = base[f"_wl_{pid}"].combine_first(base["wind_dir_deg"])
                base["snowfall_cm"] = base[f"_sl_{pid}"].combine_first(base["snowfall_cm"])

            base = base.drop(columns=[f"_pl_{pid}", f"_tl_{pid}", f"_wl_{pid}", f"_sl_{pid}", f"_pb_{pid}"])
            proveedores_ok.append(
                {
                    "id": pid,
                    "nombre": prov["nombre"],
                    "agencia": prov["agencia"],
                    "resolucion": prov["resolucion"],
                    "peso_global": pesos_cfg["global"].get(pid, prov["peso_inicial"]),
                    "peso_nnw": pesos_cfg["viento_nnw"].get(pid, prov["peso_inicial"]),
                }
            )
        except Exception as exc:
            proveedores_fallidos.append({"id": pid, "nombre": prov["nombre"], "error": str(exc)})

    base["temp_leitza_c"] = base["temp_leitza_c"].interpolate().ffill().bfill().fillna(10.0)
    base["wind_dir_deg"] = base["wind_dir_deg"].ffill().bfill().fillna(315.0)
    base["snowfall_cm"] = base["snowfall_cm"].fillna(0.0).clip(lower=0.0)

    # 3) Consenso ponderado dinámico hora a hora según dirección de viento (N/NW vs otros)
    nnw_score = calcular_score_viento_nnw(base["wind_dir_deg"].to_numpy())
    ids_ok = [p["id"] for p in proveedores_ok]

    def _calcular_consenso(prefijo: str, col_base: str) -> np.ndarray:
        n = len(base)
        out = np.zeros(n, dtype=float)
        base_vals = base[col_base].fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)

        if not ids_ok:
            return base_vals

        matriz = np.column_stack([base[f"{prefijo}_{pid}"].to_numpy(dtype=float) for pid in ids_ok])
        w_nnw = np.array([float(pesos_cfg["viento_nnw"].get(pid, 0.2)) for pid in ids_ok], dtype=float)
        w_otro = np.array([float(pesos_cfg["viento_otro"].get(pid, 0.2)) for pid in ids_ok], dtype=float)

        for i in range(n):
            fila = matriz[i]
            validos = ~np.isnan(fila)
            if validos.any():
                w = w_nnw[validos] if nnw_score[i] >= 0.45 else w_otro[validos]
                w_sum = float(np.sum(w))
                if w_sum > 0:
                    out[i] = float(np.sum(fila[validos] * w) / w_sum)
                else:
                    out[i] = float(np.mean(fila[validos]))
            else:
                out[i] = base_vals[i]
        return np.clip(out, 0.0, None)

    base["precip_leitza_mm"] = _calcular_consenso("precip_leitza", "precip_leitza_base")
    base["precip_berastegi_mm"] = _calcular_consenso("precip_berastegi", "precip_berastegi_base")

    # Mantener alias de compatibilidad con versiones previas del dashboard/log
    base["precip_leitza_icon_d2"] = base.get("precip_leitza_dwd_icon_eu", np.nan)
    base["precip_leitza_arome"] = base.get("precip_leitza_meteofrance_arome", np.nan)

    base = base.sort_values("timestamp").reset_index(drop=True)

    meta = {
        "fuente": "Multi-Proveedor (5 Agencias Meteorológicas)",
        "proveedores_ok": proveedores_ok,
        "proveedores_fallidos": proveedores_fallidos,
        "n_proveedores_ok": len(proveedores_ok),
        "modelos_activos": [p["nombre"] for p in proveedores_ok],
        "origen_pesos": pesos_cfg.get("origen", "pesos_iniciales"),
        "horas_disponibles": int(len(base)),
    }
    return base, meta


def obtener_meteo_observada_reciente(past_days: int = 16) -> pd.DataFrame:
    """
    Descarga la meteorología horaria realmente ocurrida en los últimos `past_days`
    días en Leitza y Berastegi para auditar errores (Error Meteo vs. Error Hidrológico)
    y puntuar a los 5 proveedores de precipitación.
    """
    l_cfg = PUNTOS_METEO["leitza"]
    b_cfg = PUNTOS_METEO["berastegi"]

    df_l = _consultar_open_meteo(l_cfg["lat"], l_cfg["lon"], models=None, past_days=past_days, forecast_days=1)
    df_b = _consultar_open_meteo(b_cfg["lat"], b_cfg["lon"], models=None, past_days=past_days, forecast_days=1)

    df = pd.merge(
        df_l.rename(
            columns={
                "precipitation": "precip_leitza_mm",
                "temperature_2m": "temp_leitza_c",
                "wind_direction_10m": "wind_dir_deg",
                "snowfall": "snowfall_cm",
            }
        ),
        df_b[["timestamp", "precipitation"]].rename(columns={"precipitation": "precip_berastegi_mm"}),
        on="timestamp",
        how="inner",
    )
    ahora = pd.Timestamp.now().floor("h")
    df = df[df["timestamp"] <= ahora].sort_values("timestamp").reset_index(drop=True)
    return df
