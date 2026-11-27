"""
Ejecución diaria multi-proveedor (5 agencias meteo) y bucle de autocalibración
adaptativa para el río Leitzaran — Estación C8Z1 (DFG).

Qué hace en cada ejecución:
  1) Extrae automáticamente el caudal real diezminutal y la serie horaria del día
     de la estación C8Z1 (LEITZARAN) desde el portal oficial de Diputación Foral de
     Gipuzkoa (`dfg_realtime.py`), o permite sobreescribirlo con `--caudal_actual X.X`.
  2) Registra las observaciones reales en `observaciones_reales.csv`, ejecuta la
     auditoría de errores (Error Meteo vs. Hidrológico + ranking de los 5 proveedores)
     y actualiza el factor de autocalibración adaptativa por viento N/NW y saturación.
  3) Consulta en paralelo 5 proveedores meteorológicos independientes para Leitza
     (43.078, -1.915) y Berastegi (43.124, -1.979):
       1. Météo-France (AROME HD 1.3km + ARPEGE)
       2. DWD Alemania (ICON-EU 7km)
       3. ECMWF Europa (IFS HRES 0.25°)
       4. UK Met Office Reino Unido (Unified Model)
       5. MET Norway (API directa independiente api.met.no)
  4) Simula el hidrograma a +72h tanto con el consenso ponderado como con cada uno
     de los 5 proveedores por separado, y calcula la **probabilidad horaria (0–100%)**
     de superar los 10 m³/s (umbral navegable en kayak).
  5) Guarda predicciones y logs de los 5 proveedores para seguir aprendiendo cada día
     y genera el informe HTML interactivo `dashboard_leitzaran.html`.

Uso:
  python predecir_hoy.py
  python predecir_hoy.py --caudal_actual 8.2 --caudal_hace_6h 5.1
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from auditar_errores import ejecutar_auditoria, guardar_observaciones_en_bloque
from config import (
    CALIBRACION_JSON,
    DASHBOARD_HTML,
    DATASET_MAESTRO_PARQUET,
    HORIZONTE_HORAS,
    LOG_PREDICCIONES_CSV,
    LOG_PROVEEDORES_CSV,
    MODELO_PKL,
    OBS_REALES_CSV,
    PROVEEDORES_METEO,
    ULTIMA_PREDICCION_CSV,
    UMBRAL_KAYAK_M3S,
    asegurar_directorios,
)
from dfg_realtime import descargar_c8z1_tiempo_real
from entrenar_modelo import predecir_recursivo_72h
from features import preparar_variables_meteo
from proveedores_meteo import obtener_meteo_multi_proveedor


def estimar_caudal_climatologico_mes(mes: int) -> float:
    """Fallback de referencia mensual si fallan tanto DFG en tiempo real como CLI."""
    try:
        if DATASET_MAESTRO_PARQUET.exists():
            df_m = pd.read_parquet(DATASET_MAESTRO_PARQUET, columns=["timestamp", "caudal_m3s"])
            df_m["mes"] = pd.to_datetime(df_m["timestamp"]).dt.month
            sub = df_m.loc[df_m["mes"] == mes, "caudal_m3s"]
            if len(sub) > 0:
                return round(float(sub.median()), 2)
    except Exception:
        pass
    medias_mes = {
        1: 6.5, 2: 7.2, 3: 6.2, 4: 4.5, 5: 3.4, 6: 2.3,
        7: 1.5, 8: 1.1, 9: 1.2, 10: 1.8, 11: 5.5, 12: 6.8,
    }
    return medias_mes.get(mes, 3.5)


def generar_meteo_offline_respaldo(ahora_hora: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """Respaldo offline usando ventana reciente del dataset maestro."""
    if not DATASET_MAESTRO_PARQUET.exists():
        raise RuntimeError("Sin conexión a internet y sin dataset maestro local.")
    df_m = pd.read_parquet(DATASET_MAESTRO_PARQUET).tail(15 * 24 + HORIZONTE_HORAS).copy()
    nuevos_ts = pd.date_range(
        end=ahora_hora + pd.Timedelta(hours=HORIZONTE_HORAS),
        periods=len(df_m),
        freq="h",
    )
    df_m["timestamp"] = nuevos_ts
    for idx, prov in enumerate(PROVEEDORES_METEO):
        pid = prov["id"]
        factor = 0.90 + 0.05 * idx
        df_m[f"precip_leitza_{pid}"] = (df_m["precip_leitza_mm"] * factor).round(2)
        df_m[f"precip_berastegi_{pid}"] = (df_m["precip_berastegi_mm"] * factor).round(2)
    df_m["precip_leitza_icon_d2"] = df_m["precip_leitza_dwd_icon_eu"]
    df_m["precip_leitza_arome"] = df_m["precip_leitza_meteofrance_arome"]
    return df_m.reset_index(drop=True), {
        "fuente": "Respaldo Offline",
        "proveedores_ok": [{"id": p["id"], "nombre": p["nombre"]} for p in PROVEEDORES_METEO],
        "proveedores_fallidos": [],
        "n_proveedores_ok": len(PROVEEDORES_METEO),
        "modelos_activos": [p["nombre"] for p in PROVEEDORES_METEO],
        "origen_pesos": "offline_fallback",
        "horas_disponibles": int(len(df_m)),
    }


# =============================================================================
# AUTOCALIBRACIÓN ADAPTATIVA DE CAUDAL (SESGO RECIENTE POR VIENTO Y SATURACIÓN)
# =============================================================================
def actualizar_y_calcular_calibracion(obs_df: pd.DataFrame) -> dict:
    """
    Cruza `log_predicciones.csv` contra `observaciones_reales.csv` y calcula factores
    correctores adaptativos por régimen de viento N/NW y saturación del suelo.
    """
    estado_default = {
        "actualizado_en": datetime.now().isoformat(timespec="seconds"),
        "n_pares_auditados": 0,
        "factor_global": 1.0,
        "factor_nnw": 1.0,
        "factor_otro_viento": 1.0,
        "factor_saturado": 1.0,
        "factor_seco": 1.0,
        "sesgo_medio_raw_m3s": 0.0,
        "mae_raw_m3s": None,
        "mae_calibrado_m3s": None,
        "rmse_calibrado_m3s": None,
        "acierto_10m3s_raw_pct": None,
        "acierto_10m3s_calibrado_pct": None,
    }

    if not LOG_PREDICCIONES_CSV.exists() or len(obs_df) == 0:
        CALIBRACION_JSON.write_text(json.dumps(estado_default, indent=2, ensure_ascii=False), encoding="utf-8")
        return estado_default

    log_df = pd.read_csv(LOG_PREDICCIONES_CSV)
    if len(log_df) == 0:
        CALIBRACION_JSON.write_text(json.dumps(estado_default, indent=2, ensure_ascii=False), encoding="utf-8")
        return estado_default

    log_df["target_timestamp"] = pd.to_datetime(log_df["target_timestamp"])
    obs = obs_df.copy()
    obs["timestamp"] = pd.to_datetime(obs["timestamp"]).dt.floor("h")
    obs = obs.drop_duplicates(subset=["timestamp"], keep="last")

    cruce = pd.merge(
        log_df[log_df["horizon_h"] >= 1],
        obs[["timestamp", "caudal_real_m3s"]],
        left_on="target_timestamp",
        right_on="timestamp",
        how="inner",
    )
    if len(cruce) == 0:
        CALIBRACION_JSON.write_text(json.dumps(estado_default, indent=2, ensure_ascii=False), encoding="utf-8")
        return estado_default

    cruce = cruce.sort_values("target_timestamp").reset_index(drop=True)
    edad_dias = (cruce["target_timestamp"].max() - cruce["target_timestamp"]).dt.total_seconds() / 86400.0
    pesos = np.exp(-edad_dias.to_numpy(dtype=float) / 14.0)

    ratio = (cruce["caudal_real_m3s"].to_numpy(dtype=float) + 0.5) / (
        cruce["caudal_pred_raw"].to_numpy(dtype=float) + 0.5
    )

    def _factor_amortiguado(mask: np.ndarray, k_shrink: float = 5.0) -> float:
        if mask.sum() == 0:
            return 1.0
        w = pesos[mask]
        r = ratio[mask]
        n_ef = float(w.sum())
        media_r = float(np.sum(w * r) / max(n_ef, 1e-6))
        f = (n_ef * media_r + k_shrink * 1.0) / (n_ef + k_shrink)
        return round(float(np.clip(f, 0.65, 1.45)), 4)

    mask_all = np.ones(len(cruce), dtype=bool)
    mask_nnw = cruce["viento_nnw_score"].to_numpy(dtype=float) >= 0.45
    mask_sat = cruce["saturacion_7d_mm"].to_numpy(dtype=float) >= 35.0

    y_real = cruce["caudal_real_m3s"].to_numpy(dtype=float)
    y_raw = cruce["caudal_pred_raw"].to_numpy(dtype=float)
    y_cal = cruce["caudal_pred_calibrado"].to_numpy(dtype=float)

    real_nav = y_real >= UMBRAL_KAYAK_M3S
    raw_nav = y_raw >= UMBRAL_KAYAK_M3S
    cal_nav = y_cal >= UMBRAL_KAYAK_M3S

    estado = {
        "actualizado_en": datetime.now().isoformat(timespec="seconds"),
        "n_pares_auditados": int(len(cruce)),
        "factor_global": _factor_amortiguado(mask_all, k_shrink=4.0),
        "factor_nnw": _factor_amortiguado(mask_nnw, k_shrink=5.0),
        "factor_otro_viento": _factor_amortiguado(~mask_nnw, k_shrink=5.0),
        "factor_saturado": _factor_amortiguado(mask_sat, k_shrink=5.0),
        "factor_seco": _factor_amortiguado(~mask_sat, k_shrink=5.0),
        "sesgo_medio_raw_m3s": round(float(np.mean(y_real - y_raw)), 3),
        "mae_raw_m3s": round(float(np.mean(np.abs(y_real - y_raw))), 3),
        "mae_calibrado_m3s": round(float(np.mean(np.abs(y_real - y_cal))), 3),
        "rmse_calibrado_m3s": round(float(np.sqrt(np.mean((y_real - y_cal) ** 2))), 3),
        "acierto_10m3s_raw_pct": round(float(np.mean(real_nav == raw_nav) * 100.0), 2),
        "acierto_10m3s_calibrado_pct": round(float(np.mean(real_nav == cal_nav) * 100.0), 2),
    }
    CALIBRACION_JSON.write_text(json.dumps(estado, indent=2, ensure_ascii=False), encoding="utf-8")
    return estado


def aplicar_factor_autocalibracion(
    preds_raw: np.ndarray,
    df_futuro: pd.DataFrame,
    estado_cal: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Aplica el factor corrector adaptativo por viento N/NW y saturación con rampa suave 6h."""
    n = len(preds_raw)
    nnw = df_futuro["viento_nnw_score"].to_numpy(dtype=float)
    sat = df_futuro["saturacion_7d_mm"].to_numpy(dtype=float)

    f_glob = float(estado_cal.get("factor_global", 1.0))
    f_nnw = float(estado_cal.get("factor_nnw", 1.0))
    f_otro = float(estado_cal.get("factor_otro_viento", 1.0))
    f_sat = float(estado_cal.get("factor_saturado", 1.0))
    f_seco = float(estado_cal.get("factor_seco", 1.0))

    factores = np.ones(n, dtype=float)
    for i in range(n):
        f_viento = f_nnw if nnw[i] >= 0.45 else f_otro
        f_suelo = f_sat if sat[i] >= 35.0 else f_seco
        f_obj = 0.40 * f_glob + 0.35 * f_viento + 0.25 * f_suelo
        peso_rampa = min(1.0, (i + 1) / 6.0)
        factores[i] = 1.0 + peso_rampa * (f_obj - 1.0)

    preds_cal = np.clip(preds_raw * factores, 0.25, 250.0)
    return preds_cal, factores


def calcular_probabilidad_navegable(
    preds_cal: np.ndarray,
    escenarios_prov: dict[str, np.ndarray],
    bandas_error: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Combina:
      - La dispersión entre los 5 proveedores meteorológicos (incertidumbre meteo)
      - Los residuos empíricos del modelo hidrológico por horizonte (incertidumbre hidro)
    para calcular:
      - prob_nav_pct: Probabilidad (0-100%) de superar los 10 m³/s en cada hora
      - p10_arr, p90_arr: Banda combinada P10 - P90
    """
    n = len(preds_cal)
    prob_pct = np.zeros(n, dtype=float)
    p10_arr = np.zeros(n, dtype=float)
    p90_arr = np.zeros(n, dtype=float)

    mat_prov = (
        np.column_stack(list(escenarios_prov.values()))
        if escenarios_prov
        else preds_cal.reshape(-1, 1)
    )

    for i in range(n):
        b = bandas_error.get(str(i + 1), {"p10_m3s": -1.2, "p90_m3s": 1.2, "mae_m3s": 0.9})
        # Desviación típica hidrológica estimada desde el intervalo empírico P10-P90 (2.56 * sigma)
        sigma_hidro = max(0.35, (float(b["p90_m3s"]) - float(b["p10_m3s"])) / 2.56)
        sigma_meteo = float(np.std(mat_prov[i])) if mat_prov.shape[1] > 1 else 0.0
        sigma_total = math.sqrt(sigma_hidro ** 2 + sigma_meteo ** 2)

        mu = float(preds_cal[i])
        z = (mu - UMBRAL_KAYAK_M3S) / max(sigma_total, 0.25)
        prob = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        prob_pct[i] = round(prob * 100.0, 1)

        p10_arr[i] = max(0.25, min(mu + float(b["p10_m3s"]), float(np.min(mat_prov[i]))))
        p90_arr[i] = max(mu, max(mu + float(b["p90_m3s"]), float(np.max(mat_prov[i]))))

    return prob_pct, p10_arr, p90_arr


# =============================================================================
# EXPORTACIÓN HTML STANDALONE
# =============================================================================
def exportar_dashboard_html(
    df_pred: pd.DataFrame,
    q0: float,
    meta_meteo: dict,
    estado_cal: dict,
) -> None:
    """Genera un archivo HTML interactivo (Plotly) con los 5 proveedores y prob >= 10 m³/s."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.07,
            row_heights=[0.48, 0.22, 0.30],
            subplot_titles=(
                f"Caudal Previsto C8Z1 — Consenso 5 Proveedores (Q₀ actual: {q0:.2f} m³/s)",
                "Probabilidad Horaria de Superar 10 m³/s (Umbral Kayak)",
                "Precipitación Horaria en Leitza por los 5 Proveedores Meteorológicos",
            ),
            specs=[[{"secondary_y": False}], [{"secondary_y": False}], [{"secondary_y": True}]],
        )

        # Banda P10-P90
        fig.add_trace(
            go.Scatter(
                x=list(df_pred["target_timestamp"]) + list(df_pred["target_timestamp"])[::-1],
                y=list(df_pred["caudal_p90"]) + list(df_pred["caudal_p10"])[::-1],
                fill="toself",
                fillcolor="rgba(10, 147, 150, 0.14)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Banda combinada P10–P90",
            ),
            row=1,
            col=1,
        )

        # Escenarios de los 5 proveedores
        for prov in PROVEEDORES_METEO:
            col_q = f"caudal_prov_{prov['id']}"
            if col_q in df_pred.columns and df_pred[col_q].notna().any():
                fig.add_trace(
                    go.Scatter(
                        x=df_pred["target_timestamp"],
                        y=df_pred[col_q],
                        mode="lines",
                        line=dict(color=prov["color"], width=1.2, dash="dot"),
                        opacity=0.65,
                        name=f"Escenario {prov['agencia']}",
                    ),
                    row=1,
                    col=1,
                )

        # Curva principal consenso autocalibrado
        fig.add_trace(
            go.Scatter(
                x=df_pred["target_timestamp"],
                y=df_pred["caudal_pred_calibrado"],
                mode="lines+markers",
                marker=dict(size=4),
                line=dict(color="#0A9396", width=3.2),
                name="Consenso 5 Proveedores (Autocalibrado)",
            ),
            row=1,
            col=1,
        )

        fig.add_hline(
            y=UMBRAL_KAYAK_M3S,
            line_dash="dash",
            line_color="#DC2626",
            line_width=2.4,
            annotation_text="Umbral navegable kayak (10 m³/s)",
            row=1,
            col=1,
        )

        # Probabilidad 0-100%
        fig.add_trace(
            go.Scatter(
                x=df_pred["target_timestamp"],
                y=df_pred["prob_navegable_10m3s_pct"],
                fill="tozeroy",
                fillcolor="rgba(10, 147, 150, 0.22)",
                line=dict(color="#0F766E", width=2.2),
                name="Prob. >= 10 m³/s (%)",
            ),
            row=2,
            col=1,
        )
        fig.add_hline(y=50, line_dash="dot", line_color="#64748B", row=2, col=1)

        # Barras de lluvia por proveedor
        for prov in PROVEEDORES_METEO:
            col_p = f"precip_leitza_{prov['id']}"
            if col_p in df_pred.columns and df_pred[col_p].notna().any():
                fig.add_trace(
                    go.Bar(
                        x=df_pred["target_timestamp"],
                        y=df_pred[col_p].fillna(0.0),
                        name=prov["agencia"],
                        marker_color=prov["color"],
                        opacity=0.72,
                    ),
                    row=3,
                    col=1,
                    secondary_y=False,
                )

        fig.add_trace(
            go.Scatter(
                x=df_pred["target_timestamp"],
                y=df_pred["temp_leitza_c"],
                mode="lines",
                line=dict(color="#F59E0B", width=2),
                name="Temp. Leitza (°C)",
            ),
            row=3,
            col=1,
            secondary_y=True,
        )

        fig.update_yaxes(title_text="Caudal (m³/s)", row=1, col=1)
        fig.update_yaxes(title_text="Prob (%)", range=[0, 105], row=2, col=1)
        fig.update_yaxes(title_text="Lluvia (mm/h)", row=3, col=1, secondary_y=False)
        fig.update_yaxes(title_text="Temp (°C)", row=3, col=1, secondary_y=True)
        fig.update_layout(
            title=dict(
                text=(
                    f"Predicción 72h Río Leitzaran (C8Z1) | "
                    f"{meta_meteo.get('n_proveedores_ok', 0)}/5 Proveedores Meteo Activos | "
                    f"Autocalibración: {estado_cal.get('factor_global', 1.0):.2f}x"
                ),
                font=dict(size=15),
            ),
            template="plotly_white",
            barmode="group",
            height=960,
            hovermode="x unified",
        )
        fig.write_html(str(DASHBOARD_HTML), include_plotlyjs="cdn")
    except Exception as exc:
        print(f"[AVISO] No se pudo generar HTML standalone: {exc}")


# =============================================================================
# PIPELINE PRINCIPAL DE PREDICCIÓN DIARIA
# =============================================================================
def ejecutar_prediccion(
    caudal_actual: Optional[float] = None,
    caudal_hace_3h: Optional[float] = None,
    caudal_hace_6h: Optional[float] = None,
    sin_internet: bool = False,
) -> pd.DataFrame:
    asegurar_directorios()
    if not MODELO_PKL.exists():
        raise FileNotFoundError(
            f"No existe el modelo entrenado ({MODELO_PKL}). Ejecuta primero: python entrenar_modelo.py"
        )

    paquete = joblib.load(MODELO_PKL)
    modelo = paquete["modelo"]
    feature_cols = paquete["feature_cols"]
    bandas_error = paquete.get("bandas_error_horizonte", {})

    ahora_hora = pd.Timestamp.now().floor("h")
    run_ts_str = datetime.now().isoformat(timespec="seconds")

    print("=" * 76)
    print(f"PREDICCIÓN MULTI-PROVEEDOR 72H — RÍO LEITZARAN (C8Z1) | {run_ts_str}")
    print("=" * 76)

    # 1) Obtener caudal real en tiempo real de C8Z1 (DFG Liferay portlet) + serie horaria real
    origen_q0 = "manual_cli"
    serie_c8z1_real = pd.DataFrame()
    if not sin_internet:
        print("[1/5] Consultando datos en tiempo real C8Z1 en Diputación Foral de Gipuzkoa...")
        dfg = descargar_c8z1_tiempo_real()
        if dfg["ok"]:
            serie_c8z1_real = dfg["serie_horaria"]
            guardar_observaciones_en_bloque(serie_c8z1_real, origen="gipuzkoa_eus_realtime_10min")
            print(
                f"[OK] DFG C8Z1 tiempo real: Q0={dfg['caudal_actual']:.3f} m³/s "
                f"(nivel={dfg['nivel_actual_m']} m, hora={dfg['timestamp_ultimo']}, "
                f"pluv día C8Z1={dfg['pluv_acum_dia_mm']} mm | {len(serie_c8z1_real)}h guardadas)"
            )
            if caudal_actual is None:
                caudal_actual = float(dfg["caudal_actual"])
                origen_q0 = "gipuzkoa_eus_realtime_10min"
        else:
            print(f"[AVISO] No se pudo leer C8Z1 en tiempo real ({dfg['error']}).")

    if caudal_actual is None:
        if OBS_REALES_CSV.exists():
            obs_prev = pd.read_csv(OBS_REALES_CSV)
            if len(obs_prev) > 0:
                obs_prev["timestamp"] = pd.to_datetime(obs_prev["timestamp"])
                ultima = obs_prev.sort_values("timestamp").iloc[-1]
                if (ahora_hora - ultima["timestamp"]).total_seconds() <= 12 * 3600:
                    caudal_actual = float(ultima["caudal_real_m3s"])
                    origen_q0 = "ultima_observacion_reciente"
        if caudal_actual is None:
            caudal_actual = estimar_caudal_climatologico_mes(ahora_hora.month)
            origen_q0 = "climatologia_mensual_C8Z1_fallback"
            print(f"[AVISO] Usando caudal base de referencia ({caudal_actual:.2f} m³/s).")
    elif origen_q0 == "manual_cli":
        print(f"[OK] Caudal actual C8Z1 indicado manualmente: {caudal_actual:.2f} m³/s")
        guardar_observaciones_en_bloque(
            pd.DataFrame([{"timestamp": ahora_hora, "caudal_real_m3s": float(caudal_actual)}]),
            origen="manual_cli",
        )

    # 2) Auditoría rápida de errores y actualización de pesos de los 5 proveedores + autocalibración
    print("[2/5] Actualizando autocalibración y pesos dinámicos de proveedores...")
    try:
        ejecutar_auditoria(sincronizar_dfg=False, sin_internet=sin_internet)
    except Exception as exc:
        print(f"[AVISO] Auditoría post-mortem omitida en esta pasada: {exc}")

    obs_df = pd.read_csv(OBS_REALES_CSV) if OBS_REALES_CSV.exists() else pd.DataFrame()
    estado_cal = actualizar_y_calcular_calibracion(obs_df)
    print(
        f"[OK] Autocalibración caudal: {estado_cal['n_pares_auditados']} pares | "
        f"Global={estado_cal['factor_global']:.3f}x | N/NW={estado_cal['factor_nnw']:.3f}x | "
        f"Saturado={estado_cal['factor_saturado']:.3f}x"
    )

    # 3) Consultar los 5 proveedores meteorológicos independientes (Leitza + Berastegi)
    print("[3/5] Consultando 5 proveedores meteorológicos independientes para Leitza y Berastegi...")
    if sin_internet:
        df_meteo_raw, meta_meteo = generar_meteo_offline_respaldo(ahora_hora)
    else:
        try:
            df_meteo_raw, meta_meteo = obtener_meteo_multi_proveedor()
        except Exception as exc:
            print(f"[AVISO] Error al consultar proveedores meteo ({exc}). Usando respaldo offline.")
            df_meteo_raw, meta_meteo = generar_meteo_offline_respaldo(ahora_hora)

    print(
        f"[OK] Proveedores activos ({meta_meteo['n_proveedores_ok']}/5) | "
        f"Pesos: {meta_meteo.get('origen_pesos', 'iniciales')}"
    )
    for p_ok in meta_meteo.get("proveedores_ok", []):
        print(
            f"     · {p_ok['nombre']:<42} "
            f"(peso global={p_ok.get('peso_global', 0)*100:4.1f}% | N/NW={p_ok.get('peso_nnw', 0)*100:4.1f}%)"
        )
    for p_err in meta_meteo.get("proveedores_fallidos", []):
        print(f"     ! [NO DISPONIBLE] {p_err['nombre']}: {p_err['error']}")

    # Alinear ahora_hora con la ventana real meteorológica
    ts_min_m = df_meteo_raw["timestamp"].min()
    ts_max_m = df_meteo_raw["timestamp"].max()
    if ahora_hora >= ts_max_m - pd.Timedelta(hours=24) or ahora_hora < ts_min_m:
        ahora_hora = (ts_max_m - pd.Timedelta(hours=HORIZONTE_HORAS)).floor("h")

    # 4) Construir historial real de las últimas 24h de caudal C8Z1
    if len(serie_c8z1_real) >= 4 and origen_q0 == "gipuzkoa_eus_realtime_10min":
        mapa_q = dict(zip(pd.to_datetime(serie_c8z1_real["timestamp"]).dt.floor("h"), serie_c8z1_real["caudal_real_m3s"]))
        hist_q = []
        ultimo_val = float(serie_c8z1_real["caudal_real_m3s"].iloc[0])
        for k in range(23, 0, -1):
            ts_k = ahora_hora - pd.Timedelta(hours=k)
            if ts_k in mapa_q:
                ultimo_val = float(mapa_q[ts_k])
            hist_q.append(ultimo_val)
        hist_q.append(float(caudal_actual))
    else:
        q6 = float(caudal_hace_6h) if caudal_hace_6h is not None else float(caudal_actual)
        q3 = float(caudal_hace_3h) if caudal_hace_3h is not None else 0.5 * (q6 + float(caudal_actual))
        hist_q = [q6] * 18 + list(np.linspace(q6, q3, 3, endpoint=False)) + list(np.linspace(q3, float(caudal_actual), 3))
    hist_q = [max(0.25, float(v)) for v in hist_q[-24:]]

    # 5) Simular consenso ponderado + 5 escenarios individuales por proveedor + Probabilidad >= 10 m³/s
    print("[4/5] Simulando hidrograma consenso + 5 escenarios individuales y probabilidad >= 10 m³/s...")
    df_meteo_feat = preparar_variables_meteo(df_meteo_raw)
    df_futuro = df_meteo_feat[df_meteo_feat["timestamp"] > ahora_hora].head(HORIZONTE_HORAS).reset_index(drop=True)
    if len(df_futuro) < 24:
        raise RuntimeError(f"Solo se obtuvieron {len(df_futuro)} horas futuras.")

    preds_raw = predecir_recursivo_72h(modelo, df_futuro, hist_q, feature_cols)
    preds_cal, factores_h = aplicar_factor_autocalibracion(preds_raw, df_futuro, estado_cal)

    escenarios_prov = {}
    for prov in PROVEEDORES_METEO:
        pid = prov["id"]
        col_l = f"precip_leitza_{pid}"
        col_b = f"precip_berastegi_{pid}"
        if col_l not in df_meteo_raw.columns or df_meteo_raw[col_l].notna().sum() < 12:
            continue
        df_p = df_meteo_raw.copy()
        # Solo sustituimos la precipitación futura (> ahora_hora); el pasado 15d se mantiene real
        mask_fut = df_p["timestamp"] > ahora_hora
        df_p.loc[mask_fut, "precip_leitza_mm"] = (
            df_p.loc[mask_fut, col_l].combine_first(df_p.loc[mask_fut, "precip_leitza_mm"]).fillna(0.0)
        )
        df_p.loc[mask_fut, "precip_berastegi_mm"] = (
            df_p.loc[mask_fut, col_b].combine_first(df_p.loc[mask_fut, "precip_berastegi_mm"]).fillna(0.0)
        )
        df_p_feat = preparar_variables_meteo(df_p)
        df_p_fut = df_p_feat[df_p_feat["timestamp"] > ahora_hora].head(len(df_futuro)).reset_index(drop=True)
        q_p_raw = predecir_recursivo_72h(modelo, df_p_fut, hist_q, feature_cols)
        q_p_cal, _ = aplicar_factor_autocalibracion(q_p_raw, df_p_fut, estado_cal)
        escenarios_prov[pid] = np.round(q_p_cal, 3)

    prob_nav_pct, p10_arr, p90_arr = calcular_probabilidad_navegable(preds_cal, escenarios_prov, bandas_error)

    print("[5/5] Guardando resultados, logs de auditoría y HTML interactivo...")
    datos_res = {
        "run_timestamp": run_ts_str,
        "target_timestamp": df_futuro["timestamp"],
        "horizon_h": np.arange(1, len(df_futuro) + 1),
        "caudal_q0_inicial": round(float(caudal_actual), 3),
        "caudal_pred_raw": np.round(preds_raw, 3),
        "factor_calibracion": np.round(factores_h, 4),
        "caudal_pred_calibrado": np.round(preds_cal, 3),
        "caudal_p10": np.round(p10_arr, 3),
        "caudal_p90": np.round(p90_arr, 3),
        "prob_navegable_10m3s_pct": prob_nav_pct,
        "navegable_10m3s": (preds_cal >= UMBRAL_KAYAK_M3S).astype(int),
        "precip_leitza_mm": np.round(df_futuro["precip_leitza_mm"].to_numpy(), 2),
        "precip_berastegi_mm": np.round(df_futuro["precip_berastegi_mm"].to_numpy(), 2),
        "precip_leitza_icon_d2": np.round(
            df_futuro.get("precip_leitza_dwd_icon_eu", pd.Series(np.nan, index=df_futuro.index)).to_numpy(), 2
        ),
        "precip_leitza_arome": np.round(
            df_futuro.get("precip_leitza_meteofrance_arome", pd.Series(np.nan, index=df_futuro.index)).to_numpy(), 2
        ),
        "temp_leitza_c": np.round(df_futuro["temp_leitza_c"].to_numpy(), 2),
        "temp_cota_alta_c": np.round(df_futuro["temp_cota_alta_c"].to_numpy(), 2),
        "wind_dir_deg": np.round(df_futuro["wind_dir_deg"].to_numpy(), 1),
        "viento_nnw_score": np.round(df_futuro["viento_nnw_score"].to_numpy(), 3),
        "snowfall_cm": np.round(df_futuro["snowfall_cm"].to_numpy(), 2),
        "saturacion_3d_mm": np.round(df_futuro["saturacion_3d_mm"].to_numpy(), 1),
        "saturacion_7d_mm": np.round(df_futuro["saturacion_7d_mm"].to_numpy(), 1),
        "saturacion_15d_mm": np.round(df_futuro["saturacion_15d_mm"].to_numpy(), 1),
        "origen_q0": origen_q0,
        "modelos_meteo": "|".join(meta_meteo["modelos_activos"]),
    }

    # Añadir columnas por proveedor (lluvia Leitza + caudal simulado)
    for prov in PROVEEDORES_METEO:
        pid = prov["id"]
        datos_res[f"precip_leitza_{pid}"] = np.round(
            df_futuro.get(f"precip_leitza_{pid}", pd.Series(np.nan, index=df_futuro.index)).to_numpy(), 2
        )
        datos_res[f"caudal_prov_{pid}"] = escenarios_prov.get(pid, np.full(len(df_futuro), np.nan))

    df_res = pd.DataFrame(datos_res)
    df_res.to_csv(ULTIMA_PREDICCION_CSV, index=False)

    # Log acumulativo principal (manteniendo columnas consistentes)
    cols_log_base = [
        "run_timestamp", "target_timestamp", "horizon_h", "caudal_q0_inicial",
        "caudal_pred_raw", "factor_calibracion", "caudal_pred_calibrado",
        "caudal_p10", "caudal_p90", "prob_navegable_10m3s_pct", "navegable_10m3s",
        "precip_leitza_mm", "precip_berastegi_mm", "temp_leitza_c",
        "wind_dir_deg", "viento_nnw_score", "saturacion_7d_mm", "origen_q0",
    ]
    if LOG_PREDICCIONES_CSV.exists():
        # Compatibilidad si el log previo tenía menos columnas
        prev_log = pd.read_csv(LOG_PREDICCIONES_CSV)
        pd.concat([prev_log, df_res[cols_log_base]], ignore_index=True).to_csv(LOG_PREDICCIONES_CSV, index=False)
    else:
        df_res[cols_log_base].to_csv(LOG_PREDICCIONES_CSV, index=False)

    # Log individual de los 5 proveedores para auditoría de lluvia
    cols_log_prov = [
        "run_timestamp", "target_timestamp", "horizon_h", "viento_nnw_score", "precip_leitza_mm",
    ] + [f"precip_leitza_{p['id']}" for p in PROVEEDORES_METEO]
    if LOG_PROVEEDORES_CSV.exists():
        df_res[cols_log_prov].to_csv(LOG_PROVEEDORES_CSV, mode="a", header=False, index=False)
    else:
        df_res[cols_log_prov].to_csv(LOG_PROVEEDORES_CSV, index=False)

    exportar_dashboard_html(df_res, float(caudal_actual), meta_meteo, estado_cal)

    # Parte operativo claro en consola
    idx_pico = int(df_res["caudal_pred_calibrado"].idxmax())
    fila_pico = df_res.iloc[idx_pico]
    horas_nav = df_res[df_res["caudal_pred_calibrado"] >= UMBRAL_KAYAK_M3S]
    prob_max = float(df_res["prob_navegable_10m3s_pct"].max())
    lluvia_72h = float(df_res["precip_leitza_mm"].sum())
    sat_7d = float(df_res["saturacion_7d_mm"].iloc[0])
    nnw_pct = float((df_res["viento_nnw_score"] >= 0.45).mean() * 100.0)

    print("\n" + "-" * 76)
    print("PARTE OPERATIVO KAYAK — RÍO LEITZARAN (C8Z1) | PRÓXIMAS 72 HORAS")
    print("-" * 76)
    print(f"  Caudal actual (Q0)        : {caudal_actual:.3f} m³/s ({origen_q0})")
    print(f"  Saturación suelo (7d)     : {sat_7d:.1f} mm | Lluvia consenso 72h Leitza: {lluvia_72h:.1f} mm")
    print("  Lluvia acumulada 72h Leitza por proveedor:")
    for prov in PROVEEDORES_METEO:
        col_p = f"precip_leitza_{prov['id']}"
        col_q = f"caudal_prov_{prov['id']}"
        if col_p in df_res.columns and df_res[col_p].notna().any():
            p_sum = float(df_res[col_p].fillna(0.0).sum())
            q_max_p = float(df_res[col_q].max()) if col_q in df_res.columns else np.nan
            print(f"     · {prov['nombre']:<42}: {p_sum:5.1f} mm  ->  pico {q_max_p:5.2f} m³/s")
    print(f"  Viento componente N/NW    : {nnw_pct:.0f}% de las horas")
    print(
        f"  PICO DE CRECIDA CONSENSO  : {fila_pico['caudal_pred_calibrado']:.2f} m³/s "
        f"el {fila_pico['target_timestamp']} (+{int(fila_pico['horizon_h'])}h) | "
        f"Prob. máx >=10 m³/s: {prob_max:.0f}%"
    )
    if len(horas_nav) > 0:
        print(f"  >>> ALERTA NAVEGABLE (>=10 m³/s): SÍ ({len(horas_nav)}h) | "
              f"{horas_nav['target_timestamp'].iloc[0]} --> {horas_nav['target_timestamp'].iloc[-1]}")
    else:
        print(f"  >>> ESTADO NAVEGABLE      : NO alcanza 10 m³/s en consenso (prob. máx={prob_max:.0f}%).")
    print("-" * 76)
    return df_res


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predicción horaria 72h multi-proveedor (5 agencias) y autocalibración Leitzaran C8Z1."
    )
    parser.add_argument("--caudal_actual", type=float, default=None, help="Sobreescribe Q0 C8Z1 manual (m³/s).")
    parser.add_argument("--caudal_hace_3h", type=float, default=None, help="Opcional: caudal hace 3h.")
    parser.add_argument("--caudal_hace_6h", type=float, default=None, help="Opcional: caudal hace 6h.")
    parser.add_argument("--sin-internet", action="store_true", help="Modo respaldo offline.")
    args = parser.parse_args()

    ejecutar_prediccion(
        caudal_actual=args.caudal_actual,
        caudal_hace_3h=args.caudal_hace_3h,
        caudal_hace_6h=args.caudal_hace_6h,
        sin_internet=args.sin_internet,
    )


if __name__ == "__main__":
    main()
