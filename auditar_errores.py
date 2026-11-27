"""
Módulo de auditoría diaria de éxitos/fracasos, análisis de errores (Meteo vs. Hidrología),
generación de informe de mejora hacia el 95% y aprendizaje continuo para el río Leitzaran (C8Z1).

Capacidades:
  1) Diario de Éxitos y Fracasos Predictivos día a día (`diario_auditoria_diaria.csv`):
     Evalúa cada jornada con veredicto (ÉXITO / ACEPTABLE / FRACASO), error de pico,
     desfase horario, clasificación kayak (10 m³/s), causa raíz y mejor/peor proveedor.
  2) Separación Error Meteorológico vs. Error Hidrológico Puro (hindcast con lluvia real).
  3) Ranking y Ponderación Dinámica de los 5 Proveedores Meteorológicos (Global y N/NW),
     incorporando también el pluviómetro real de la estación C8Z1 (`pluv_c8z1_mm`).
  4) Generador de Informe Ejecutivo de Mejora hacia el 95% (`informe_mejora_leitzaran.md`):
     Analiza automáticamente los errores cometidos y redacta propuestas priorizadas
     de mejora listas para leer o descargar desde el dashboard.
  5) Importación en bloque de CSV horarios (`--importar-c8z1`) y reentrenamiento
     incremental de LightGBM con peso 3.0x a los datos horarios 100% reales (`--reentrenar`).

Uso:
  python auditar_errores.py --sincronizar-dfg
  python auditar_errores.py --sincronizar-dfg --reentrenar
  python auditar_errores.py --importar-c8z1 datos_historicos/c8z1_semana.csv --reentrenar
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from config import (
    AUDITORIA_ERRORES_JSON,
    CALIBRACION_JSON,
    DATASET_MAESTRO_CSV,
    DATASET_MAESTRO_PARQUET,
    DIARIO_AUDITORIA_CSV,
    INFORME_MEJORA_MD,
    LOG_PREDICCIONES_CSV,
    LOG_PROVEEDORES_CSV,
    MODELO_PKL,
    OBS_REALES_CSV,
    PESOS_PROVEEDORES_JSON,
    PROVEEDORES_METEO,
    UMBRAL_KAYAK_M3S,
    asegurar_directorios,
)
from datos_historicos.ingestar_datos import cargar_caudal_horario_csv
from dfg_realtime import descargar_c8z1_tiempo_real
from entrenar_modelo import entrenar, predecir_recursivo_72h
from features import preparar_variables_meteo
from proveedores_meteo import obtener_meteo_observada_reciente

OBJETIVO_ACIERTO_PCT = 95.0

NOMBRES_CORTOS_PROV = {
    "meteofrance_arome": "AROME HD",
    "dwd_icon_eu": "ICON-EU",
    "ecmwf_ifs": "ECMWF",
    "ukmo_unified": "UK Met Office",
    "met_norway": "MET Norway",
}


def guardar_observaciones_en_bloque(df_nuevas: pd.DataFrame, origen: str) -> pd.DataFrame:
    """Añade una serie horaria real de C8Z1 (caudal + pluviómetro real si existe) a `observaciones_reales.csv`."""
    asegurar_directorios()
    if len(df_nuevas) == 0:
        return pd.read_csv(OBS_REALES_CSV) if OBS_REALES_CSV.exists() else pd.DataFrame()

    tmp = df_nuevas.copy()
    col_q = "caudal_real_m3s" if "caudal_real_m3s" in tmp.columns else "caudal_m3s"
    clean = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(tmp["timestamp"]).dt.floor("h").dt.strftime("%Y-%m-%d %H:%M:%S"),
            "caudal_real_m3s": pd.to_numeric(tmp[col_q], errors="coerce").round(3),
            "pluv_c8z1_mm": (
                pd.to_numeric(tmp["pluv_c8z1_mm"], errors="coerce").round(2)
                if "pluv_c8z1_mm" in tmp.columns
                else np.nan
            ),
            "origen": origen,
            "registrado_en": datetime.now().isoformat(timespec="seconds"),
        }
    ).dropna(subset=["timestamp", "caudal_real_m3s"])

    if OBS_REALES_CSV.exists():
        prev = pd.read_csv(OBS_REALES_CSV)
        if "pluv_c8z1_mm" not in prev.columns:
            prev["pluv_c8z1_mm"] = np.nan
        comb = pd.concat([prev, clean], ignore_index=True)
        comb = comb.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp")
    else:
        comb = clean.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp")

    comb.to_csv(OBS_REALES_CSV, index=False)
    return comb.reset_index(drop=True)


def auditar_proveedores_y_actualizar_pesos(
    df_obs_meteo: pd.DataFrame,
    df_obs_caudal: Optional[pd.DataFrame] = None,
) -> dict:
    """
    Evalúa cada uno de los 5 proveedores de precipitación en `log_proveedores_meteo.csv`
    contra la lluvia horaria observada en Leitza (y contrasta también contra el pluviómetro
    real de C8Z1 cuando está disponible), actualizando `pesos_proveedores_meteo.json`.
    """
    pesos_init = {p["id"]: float(p["peso_inicial"]) for p in PROVEEDORES_METEO}
    resultado_pesos = {
        "actualizado_en": datetime.now().isoformat(timespec="seconds"),
        "origen": "pesos_iniciales_por_resolucion",
        "n_horas_meteo_auditadas": 0,
        "usa_pluviometro_c8z1": False,
        "global": dict(pesos_init),
        "viento_nnw": dict(pesos_init),
        "viento_otro": dict(pesos_init),
        "metricas_por_proveedor": {},
    }

    def _rellenar_vacio() -> dict:
        for p in PROVEEDORES_METEO:
            resultado_pesos["metricas_por_proveedor"][p["id"]] = {
                "nombre": p["nombre"],
                "agencia": p["agencia"],
                "resolucion": p["resolucion"],
                "n_horas": 0,
                "mae_mm_h": None,
                "sesgo_ratio": None,
                "mae_nnw_mm_h": None,
                "peso_global": pesos_init[p["id"]],
                "peso_nnw": pesos_init[p["id"]],
            }
        PESOS_PROVEEDORES_JSON.write_text(
            json.dumps(resultado_pesos, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return resultado_pesos

    if not LOG_PROVEEDORES_CSV.exists() or len(df_obs_meteo) == 0:
        return _rellenar_vacio()

    log_p = pd.read_csv(LOG_PROVEEDORES_CSV)
    if len(log_p) == 0:
        return _rellenar_vacio()

    log_p["target_timestamp"] = pd.to_datetime(log_p["target_timestamp"])
    obs_m = df_obs_meteo.copy()
    obs_m["timestamp"] = pd.to_datetime(obs_m["timestamp"])

    # Si tenemos pluviómetro real de la estación C8Z1, lo incorporamos como referencia física complementaria
    # (Leitza en cabecera suele recoger ~1.15x más lluvia orográfica que C8Z1 en fondo de valle)
    ref_lluvia = obs_m[["timestamp", "precip_leitza_mm"]].rename(
        columns={"precip_leitza_mm": "lluvia_obs_openmeteo_mm"}
    )
    if df_obs_caudal is not None and "pluv_c8z1_mm" in df_obs_caudal.columns:
        pluv_df = df_obs_caudal[["timestamp", "pluv_c8z1_mm"]].copy()
        pluv_df["timestamp"] = pd.to_datetime(pluv_df["timestamp"]).dt.floor("h")
        pluv_df = pluv_df.dropna(subset=["pluv_c8z1_mm"]).drop_duplicates("timestamp", keep="last")
        if len(pluv_df) > 0:
            ref_lluvia = ref_lluvia.merge(pluv_df, on="timestamp", how="left")
            resultado_pesos["usa_pluviometro_c8z1"] = True

    if "pluv_c8z1_mm" in ref_lluvia.columns:
        # Combinar 60% pluviómetro físico real (escalado x1.15 a cabecera) + 40% reanálisis Leitza
        # cuando existe lectura real de pluviómetro C8Z1
        ref_lluvia["lluvia_real_leitza_mm"] = np.where(
            ref_lluvia["pluv_c8z1_mm"].notna(),
            0.60 * (ref_lluvia["pluv_c8z1_mm"] * 1.15) + 0.40 * ref_lluvia["lluvia_obs_openmeteo_mm"],
            ref_lluvia["lluvia_obs_openmeteo_mm"],
        )
    else:
        ref_lluvia["lluvia_real_leitza_mm"] = ref_lluvia["lluvia_obs_openmeteo_mm"]

    cruce = pd.merge(
        log_p[log_p["horizon_h"] >= 1],
        ref_lluvia[["timestamp", "lluvia_real_leitza_mm"]],
        left_on="target_timestamp",
        right_on="timestamp",
        how="inner",
    )

    if len(cruce) == 0:
        return _rellenar_vacio()

    resultado_pesos["n_horas_meteo_auditadas"] = int(len(cruce))
    mask_nnw = cruce["viento_nnw_score"].to_numpy(dtype=float) >= 0.45

    def _calcular_pesos_regimen(sub_df: pd.DataFrame, k_shrink: float = 24.0) -> tuple[dict, dict]:
        scores = {}
        maes = {}
        for p in PROVEEDORES_METEO:
            pid = p["id"]
            col = f"precip_leitza_{pid}"
            if col not in sub_df.columns:
                maes[pid] = None
                scores[pid] = pesos_init[pid]
                continue
            valido = sub_df[[col, "lluvia_real_leitza_mm"]].dropna()
            n_val = len(valido)
            if n_val == 0:
                maes[pid] = None
                scores[pid] = pesos_init[pid]
                continue

            con_lluvia = valido[(valido[col] >= 0.1) | (valido["lluvia_real_leitza_mm"] >= 0.1)]
            eval_df = con_lluvia if len(con_lluvia) >= 3 else valido
            mae = float(np.mean(np.abs(eval_df[col] - eval_df["lluvia_real_leitza_mm"])))
            maes[pid] = round(mae, 3)

            inv_err = 1.0 / (mae + 0.35)
            alpha = n_val / (n_val + k_shrink)
            scores[pid] = (1.0 - alpha) * pesos_init[pid] + alpha * inv_err

        total = sum(scores.values()) or 1.0
        pesos_norm = {pid: round(float(val / total), 4) for pid, val in scores.items()}
        return pesos_norm, maes

    pesos_glob, maes_glob = _calcular_pesos_regimen(cruce, k_shrink=24.0)
    pesos_nnw, maes_nnw = _calcular_pesos_regimen(cruce.loc[mask_nnw], k_shrink=16.0)
    pesos_otro, _ = _calcular_pesos_regimen(cruce.loc[~mask_nnw], k_shrink=16.0)

    fuente_ref = "pluviómetro C8Z1 + Leitza" if resultado_pesos["usa_pluviometro_c8z1"] else "reanálisis Leitza"
    resultado_pesos["origen"] = f"autocalibrado ({len(cruce)}h · ref: {fuente_ref})"
    resultado_pesos["global"] = pesos_glob
    resultado_pesos["viento_nnw"] = pesos_nnw
    resultado_pesos["viento_otro"] = pesos_otro

    for p in PROVEEDORES_METEO:
        pid = p["id"]
        col = f"precip_leitza_{pid}"
        n_h = 0
        sesgo = None
        if col in cruce.columns:
            valido = cruce[[col, "lluvia_real_leitza_mm"]].dropna()
            n_h = int(len(valido))
            if n_h > 0:
                suma_real = float(valido["lluvia_real_leitza_mm"].sum())
                suma_pred = float(valido[col].sum())
                if suma_real > 0.5:
                    sesgo = round(suma_pred / suma_real, 3)
        resultado_pesos["metricas_por_proveedor"][pid] = {
            "nombre": p["nombre"],
            "agencia": p["agencia"],
            "resolucion": p["resolucion"],
            "n_horas": n_h,
            "mae_mm_h": maes_glob.get(pid),
            "sesgo_ratio": sesgo,
            "mae_nnw_mm_h": maes_nnw.get(pid),
            "peso_global": pesos_glob[pid],
            "peso_nnw": pesos_nnw[pid],
        }

    PESOS_PROVEEDORES_JSON.write_text(
        json.dumps(resultado_pesos, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return resultado_pesos


def construir_diario_auditoria_diaria(
    cruce: pd.DataFrame,
    df_obs_caudal: pd.DataFrame,
    df_obs_meteo: pd.DataFrame,
    hindcast_por_ts: dict,
    pesos_info: dict,
) -> pd.DataFrame:
    """
    Construye el diario de éxitos y fracasos predictivos DÍA A DÍA (`diario_auditoria_diaria.csv`).
    Para cada fecha natural evalúa la precisión del umbral 10 m³/s, el pico real vs predicho,
    la causa raíz (error meteo vs hidrológico vs fase) y el mejor/peor proveedor del día.
    """
    cols = [
        "fecha", "n_horas", "pico_real_m3s", "pico_pred_m3s", "error_pico_m3s",
        "desfase_pico_h", "mae_dia_m3s", "acierto_10m3s_pct", "veredicto",
        "clasificacion_kayak", "pct_error_meteo_dia", "causa_raiz",
        "mejor_proveedor", "peor_proveedor", "pluv_real_c8z1_mm",
    ]
    if len(cruce) == 0:
        df_vacio = pd.DataFrame(columns=cols)
        df_vacio.to_csv(DIARIO_AUDITORIA_CSV, index=False)
        return df_vacio

    # Para cada hora objetivo elegimos la predicción más representativa (horizonte más cercano a 24h, o >= 1h)
    c = cruce.copy()
    c["dist_24h"] = (c["horizon_h"] - 24).abs()
    c_dia_eval = (
        c.sort_values(["target_timestamp", "dist_24h"])
        .drop_duplicates(subset=["target_timestamp"], keep="first")
        .sort_values("target_timestamp")
        .reset_index(drop=True)
    )
    c_dia_eval["fecha"] = c_dia_eval["target_timestamp"].dt.strftime("%Y-%m-%d")

    # Pluviómetro real diario de C8Z1 si existe
    pluv_por_dia = {}
    if "pluv_c8z1_mm" in df_obs_caudal.columns:
        tmp_p = df_obs_caudal.copy()
        tmp_p["fecha"] = pd.to_datetime(tmp_p["timestamp"]).dt.strftime("%Y-%m-%d")
        pluv_por_dia = tmp_p.groupby("fecha")["pluv_c8z1_mm"].sum(min_count=1).to_dict()

    # Evaluar proveedores día a día si existe log_proveedores_meteo.csv
    prov_por_dia = {}
    if LOG_PROVEEDORES_CSV.exists() and len(df_obs_meteo) > 0:
        lp = pd.read_csv(LOG_PROVEEDORES_CSV)
        if len(lp) > 0:
            lp["target_timestamp"] = pd.to_datetime(lp["target_timestamp"])
            om = df_obs_meteo[["timestamp", "precip_leitza_mm"]].rename(
                columns={"precip_leitza_mm": "lluvia_real_leitza_mm"}
            )
            om["timestamp"] = pd.to_datetime(om["timestamp"])
            cp = pd.merge(lp[lp["horizon_h"] >= 1], om, left_on="target_timestamp", right_on="timestamp", how="inner")
            if len(cp) > 0:
                cp["fecha"] = cp["target_timestamp"].dt.strftime("%Y-%m-%d")
                for fecha_d, g_p in cp.groupby("fecha"):
                    maes_d = {}
                    for p in PROVEEDORES_METEO:
                        col_p = f"precip_leitza_{p['id']}"
                        if col_p in g_p.columns and g_p[col_p].notna().any():
                            maes_d[NOMBRES_CORTOS_PROV.get(p["id"], p["agencia"])] = float(
                                np.mean(np.abs(g_p[col_p].fillna(0.0) - g_p["lluvia_real_leitza_mm"]))
                            )
                    if maes_d:
                        orden = sorted(maes_d.items(), key=lambda kv: kv[1])
                        prov_por_dia[fecha_d] = (orden[0][0], orden[-1][0])

    filas = []
    for fecha_str, grp in c_dia_eval.groupby("fecha"):
        grp = grp.sort_values("target_timestamp")
        y_r = grp["caudal_real_m3s"].to_numpy(dtype=float)
        y_p = grp["caudal_pred_calibrado"].to_numpy(dtype=float)

        real_nav = y_r >= UMBRAL_KAYAK_M3S
        pred_nav = y_p >= UMBRAL_KAYAK_M3S
        acc = float(np.mean(real_nav == pred_nav) * 100.0)
        mae_d = float(np.mean(np.abs(y_r - y_p)))

        pico_r = float(np.max(y_r))
        pico_p = float(np.max(y_p))
        err_pico = round(pico_p - pico_r, 2)
        t_r = grp.loc[grp["caudal_real_m3s"].idxmax(), "target_timestamp"]
        t_p = grp.loc[grp["caudal_pred_calibrado"].idxmax(), "target_timestamp"]
        desfase_h = round(float((t_p - t_r).total_seconds() / 3600.0), 1)

        # Clasificación operativa del día para kayak
        dia_real_nav = pico_r >= UMBRAL_KAYAK_M3S
        dia_pred_nav = pico_p >= UMBRAL_KAYAK_M3S
        if dia_real_nav and dia_pred_nav:
            clas_kayak = "Acierto Navegable (TP)"
        elif (not dia_real_nav) and (not dia_pred_nav):
            clas_kayak = "Acierto Bajo/Seco (TN)"
        elif dia_pred_nav and (not dia_real_nav):
            clas_kayak = "Falsa Alarma (FP)"
        else:
            clas_kayak = "Bajada Perdida (FN)"

        # Veredicto claro de éxito / aceptable / fracaso
        if acc >= OBJETIVO_ACIERTO_PCT and (abs(err_pico) <= 2.5 or (not dia_real_nav and not dia_pred_nav)):
            veredicto = "ÉXITO"
        elif acc >= 85.0 and clas_kayak.startswith("Acierto"):
            veredicto = "ACEPTABLE"
        else:
            veredicto = "FRACASO"

        # Porcentaje error meteo vs hidrológico específico del día
        e_met, e_hid = [], []
        for _, row in grp.iterrows():
            ts_t = row["target_timestamp"]
            if ts_t in hindcast_por_ts:
                q_h = hindcast_por_ts[ts_t]
                e_hid.append(abs(float(row["caudal_real_m3s"]) - q_h))
                e_met.append(abs(float(row["caudal_pred_raw"]) - q_h))
        pct_met_dia = None
        if e_met:
            s_tot = max(float(np.mean(e_met)) + float(np.mean(e_hid)), 1e-6)
            pct_met_dia = round(float(np.mean(e_met)) / s_tot * 100.0, 1)

        # Causa raíz legible
        mejor_p, peor_p = prov_por_dia.get(fecha_str, ("N/D", "N/D"))
        if veredicto == "ÉXITO":
            causa = f"Predicción clavada (MAE {mae_d:.2f} m³/s; pico {pico_p:.1f} vs real {pico_r:.1f} m³/s)."
        elif pct_met_dia is not None and pct_met_dia >= 55.0:
            sentido = "sobrestimó" if err_pico > 0 else "subestimó"
            causa = f"Error meteo ({pct_met_dia:.0f}%): la lluvia prevista {sentido} la crecida (peor: {peor_p})."
        elif abs(desfase_h) >= 2.0:
            causa = f"Error de fase temporal ({desfase_h:+.1f}h): el frente llegó a distinta hora."
        else:
            sentido = "sobrestimó" if err_pico > 0 else "subestimó"
            causa = f"Error hidrológico: respuesta de cuenca {sentido} el pico en {err_pico:+.1f} m³/s."

        pluv_d = pluv_por_dia.get(fecha_str)
        filas.append(
            {
                "fecha": fecha_str,
                "n_horas": int(len(grp)),
                "pico_real_m3s": round(pico_r, 2),
                "pico_pred_m3s": round(pico_p, 2),
                "error_pico_m3s": err_pico,
                "desfase_pico_h": desfase_h,
                "mae_dia_m3s": round(mae_d, 2),
                "acierto_10m3s_pct": round(acc, 1),
                "veredicto": veredicto,
                "clasificacion_kayak": clas_kayak,
                "pct_error_meteo_dia": pct_met_dia,
                "causa_raiz": causa,
                "mejor_proveedor": mejor_p,
                "peor_proveedor": peor_p,
                "pluv_real_c8z1_mm": round(float(pluv_d), 1) if pd.notna(pluv_d) else np.nan,
            }
        )

    df_diario = pd.DataFrame(filas, columns=cols).sort_values("fecha", ascending=False).reset_index(drop=True)
    df_diario.to_csv(DIARIO_AUDITORIA_CSV, index=False)
    return df_diario


def generar_propuestas_mejora(
    informe: dict,
    df_diario: pd.DataFrame,
    pesos_info: dict,
    n_obs_reales_totales: int,
) -> list[dict]:
    """
    Analiza los errores reales acumulados y genera un plan priorizado de propuestas
    concretas de mejora para acercar la precisión operativa al objetivo del 95%.
    """
    propuestas = []
    acc_actual = informe.get("acierto_10m3s_pct")
    desc = informe.get("descomposicion_error", {})
    mc = informe.get("matriz_confusion_10m3s", {})
    picos = informe.get("errores_picos_crecida", {})
    metricas_p = pesos_info.get("metricas_por_proveedor", {})

    # 1) Diagnóstico meteorológico y sesgo individual de proveedores
    if desc.get("disponible") and (desc.get("pct_error_meteo") or 0) >= 55.0:
        peor = None
        for pid, mp in metricas_p.items():
            if mp.get("mae_mm_h") is not None:
                if peor is None or mp["mae_mm_h"] > peor[1]["mae_mm_h"]:
                    peor = (pid, mp)
        detalle_peor = ""
        if peor:
            sesgo_txt = f" (sesgo {peor[1]['sesgo_ratio']:.2f}x)" if peor[1].get("sesgo_ratio") else ""
            detalle_peor = (
                f" El mayor error proviene de **{peor[1]['nombre']}** "
                f"(MAE `{peor[1]['mae_mm_h']:.2f} mm/h`{sesgo_txt}), cuyo peso ya ha sido reducido "
                f"automáticamente al `{peor[1]['peso_global']*100:.1f}%`."
            )
        propuestas.append(
            {
                "prioridad": "ALTA",
                "area": "Meteorología (5 Proveedores)",
                "problema": f"El {desc['pct_error_meteo']:.0f}% del error total proviene de la previsión de lluvia.{detalle_peor}",
                "accion_propuesta": (
                    "Mantener la auditoría diaria para consolidar pesos dinámicos por dirección de viento (N/NW vs otros) "
                    "y añadir un corrector multiplicativo de sesgo individual por proveedor si mantiene sesgo >20% tras 7 días."
                ),
                "impacto_esperado": "+4 a +7 puntos en precisión >10 m³/s",
            }
        )

    # 2) Falsas alarmas vs Bajadas perdidas en el umbral 10 m³/s
    fp = int(mc.get("FP_falsa_alarma", 0))
    fn = int(mc.get("FN_bajada_perdida", 0))
    if fp > fn and fp >= 2:
        propuestas.append(
            {
                "prioridad": "ALTA",
                "area": "Calibración Umbral 10 m³/s (Falsas Alarmas)",
                "problema": f"Se han registrado {fp} horas de falsa alarma (predijo >=10 m³/s y el río quedó por debajo) frente a {fn} bajadas perdidas.",
                "accion_propuesta": (
                    "El factor adaptativo ya está reduciendo la sobreestimación en suelo saturado. "
                    "Como regla operativa hasta superar el 95%, exige al menos **65% de probabilidad** en la curva "
                    "de probabilidad horaria antes de confirmar salida de kayak."
                ),
                "impacto_esperado": "Reducción >50% en falsas alarmas de desplazamiento",
            }
        )
    elif fn > fp and fn >= 2:
        propuestas.append(
            {
                "prioridad": "ALTA",
                "area": "Calibración Umbral 10 m³/s (Bajadas Perdidas)",
                "problema": f"El modelo se quedó corto en {fn} horas que sí superaron los 10 m³/s.",
                "accion_propuesta": (
                    "Aumentar sensibilidad en entradas de componente N/NW (viento orográfico) y revisar "
                    "si la lluvia en cabecera (Leitza) superó a los modelos globales."
                ),
                "impacto_esperado": "+3 a +5 puntos en recall de crecidas navegables",
            }
        )

    # 3) Error de fase o magnitud en picos de crecida
    if picos.get("n_eventos", 0) > 0 and (picos.get("error_magnitud_pico_medio_m3s") or 0) >= 3.0:
        propuestas.append(
            {
                "prioridad": "MEDIA-ALTA",
                "area": "Forma y Magnitud Real de Crecidas Horarias",
                "problema": (
                    f"Error medio en magnitud de pico de `{picos['error_magnitud_pico_medio_m3s']:.2f} m³/s` "
                    f"(desfase medio `{picos['error_fase_pico_medio_h']:.1f}h`)."
                ),
                "accion_propuesta": (
                    "El modelo base se entrenó con 15 años de medias diarias desagregadas. "
                    "Reentrenar LightGBM periódicamente con las horas 100% reales capturadas de DFG C8Z1 "
                    "(ahora con peso 3.0x automático) o cargar el histórico horario oficial de Gipuzkoa/Navarra."
                ),
                "impacto_esperado": "Reducción del 30-50% del error de pico en avenidas rápidas",
            }
        )

    # 4) Reentrenamiento incremental con datos horarios reales acumulados
    if n_obs_reales_totales >= 24:
        propuestas.append(
            {
                "prioridad": "MEDIA",
                "area": "Aprendizaje Profundo (Reentrenamiento LightGBM)",
                "problema": f"Tienes {n_obs_reales_totales} horas reales 100% horarias de C8Z1 acumuladas en `observaciones_reales.csv`.",
                "accion_propuesta": (
                    "Pulsa **'Reentrenar LightGBM con datos reales'** en el dashboard (recomendado cada semana o tras cada crecida) "
                    "para incorporar estas crecidas reales con peso 3.0x dentro del modelo."
                ),
                "impacto_esperado": "Mejora progresiva del error hidrológico puro cada semana",
            }
        )

    # 5) Base muestral y automatización diaria
    n_dias = len(df_diario)
    if n_dias < 14:
        propuestas.append(
            {
                "prioridad": "MEDIA",
                "area": "Muestra de Auditoría Diaria",
                "problema": f"Solo hay {n_dias} día(s) auditado(s) hasta ahora; se necesitan 10–14 días variados (seco + 2-3 frentes) para estabilizar pesos y sesgos.",
                "accion_propuesta": (
                    "Ejecutar `predecir_hoy.py` y `auditar_errores.py --sincronizar-dfg` de forma automática "
                    "cada día (08:00 y 20:00) mediante `activar_auditoria_diaria.bat` o `/schedule`."
                ),
                "impacto_esperado": "Convergencia estable hacia el objetivo >95% en 2-3 semanas",
            }
        )

    if acc_actual is not None and acc_actual >= OBJETIVO_ACIERTO_PCT:
        propuestas.insert(
            0,
            {
                "prioridad": "OBJETIVO CUMPLIDO",
                "area": "Mantenimiento >95%",
                "problema": f"La precisión acumulada ({acc_actual:.1f}%) ya supera el objetivo del 95%.",
                "accion_propuesta": "Seguir auditando diariamente para vigilar cambios estacionales (deshielo invernal / estiaje).",
                "impacto_esperado": "Estabilidad operativa a largo plazo",
            },
        )

    return propuestas


def generar_informe_markdown(
    informe: dict,
    df_diario: pd.DataFrame,
    pesos_info: dict,
    propuestas: list[dict],
) -> str:
    """Genera y guarda el informe ejecutivo de errores y plan de mejora en Markdown."""
    ahora_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    acc = informe.get("acierto_10m3s_pct")
    acc_txt = f"{acc:.1f}%" if acc is not None else "Pendiente de primeros cruces"
    brecha_txt = (
        f"+{max(0.0, OBJETIVO_ACIERTO_PCT - acc):.1f} puntos hasta el 95%"
        if acc is not None
        else "En calibración inicial"
    )
    desc = informe.get("descomposicion_error", {})
    mc = informe.get("matriz_confusion_10m3s", {})
    picos = informe.get("errores_picos_crecida", {})

    n_exitos = int((df_diario["veredicto"] == "ÉXITO").sum()) if len(df_diario) else 0
    n_acept = int((df_diario["veredicto"] == "ACEPTABLE").sum()) if len(df_diario) else 0
    n_frac = int((df_diario["veredicto"] == "FRACASO").sum()) if len(df_diario) else 0

    lineas = [
        "# Informe de Auditoría Predictiva y Plan de Mejora hacia el 95% — Río Leitzaran (C8Z1)",
        f"**Generado:** `{ahora_str}` | **Objetivo operativo:** `>= 95.0%` de acierto en umbral kayak (`10 m³/s`)",
        "",
        "---",
        "",
        "## 1. Resumen Ejecutivo de Precisión",
        f"- **Precisión acumulada (>10 m³/s):** **{acc_txt}** ({brecha_txt})",
        f"- **Horas reales auditadas:** `{informe.get('n_horas_caudal_auditadas', 0)}` h | **MAE total:** `{informe.get('mae_total_m3s', 'N/D')} m³/s` | **RMSE:** `{informe.get('rmse_total_m3s', 'N/D')} m³/s`",
        f"- **Balance de días evaluados ({len(df_diario)} días):** `{n_exitos}` Éxitos · `{n_acept}` Aceptables · `{n_frac}` Fracasos / a pulir",
        f"- **Matriz Kayak (`10 m³/s`):** Aciertos Navegable (`TP={mc.get('TP', 0)}`) · Aciertos Bajo (`TN={mc.get('TN', 0)}`) · Falsas Alarmas (`FP={mc.get('FP_falsa_alarma', 0)}`) · Bajadas Perdidas (`FN={mc.get('FN_bajada_perdida', 0)}`)",
        "",
        "## 2. Diagnóstico Técnico: ¿Dónde Están los Errores?",
    ]

    if desc.get("disponible"):
        lineas.extend(
            [
                f"- **Error Meteorológico (lluvia prevista):** `{desc['pct_error_meteo']:.1f}%` (MAE atribuible: `{desc['mae_meteorologico_atribuible_m3s']:.2f} m³/s`)",
                f"- **Error Hidrológico Puro (lluvia real -> caudal):** `{desc['pct_error_hidrologico']:.1f}%` (MAE puro: `{desc['mae_hidrologico_puro_m3s']:.2f} m³/s`)",
                f"- **Error medio en picos de crecida:** `{picos.get('error_magnitud_pico_medio_m3s', 'N/D')} m³/s` | **Desfase temporal medio:** `{picos.get('error_fase_pico_medio_h', 'N/D')} h`",
                f"- **Conclusión automática:** {desc['diagnostico']}",
            ]
        )
    else:
        lineas.append(f"- {desc.get('diagnostico', 'Aún sin datos suficientes para descomponer errores.')}")

    lineas.extend(["", "## 3. Diario de Éxitos y Fracasos Predictivos (Día a Día)"])
    if len(df_diario) > 0:
        lineas.append("| Fecha | Veredicto | Acierto >10 | Pico Real | Pico Pred. | Error Pico | Clasificación Kayak | Causa Raíz |")
        lineas.append("|---|---|---:|---:|---:|---:|---|---|")
        for _, r in df_diario.iterrows():
            lineas.append(
                f"| {r['fecha']} | **{r['veredicto']}** | {r['acierto_10m3s_pct']:.1f}% | "
                f"{r['pico_real_m3s']:.2f} | {r['pico_pred_m3s']:.2f} | {r['error_pico_m3s']:+.2f} m³/s | "
                f"{r['clasificacion_kayak']} | {r['causa_raiz']} |"
            )
    else:
        lineas.append("_Todavía no hay jornadas cerradas con predicción previa + caudal real observado._")

    lineas.extend(["", "## 4. Rendimiento y Pesos Actuales de los 5 Proveedores Meteorológicos"])
    lineas.append(f"_Fuente de referencia de lluvia:_ `{pesos_info.get('origen', 'inicial')}`")
    lineas.append("")
    lineas.append("| Proveedor | Peso Global | Peso N/NW | MAE Lluvia (mm/h) | Sesgo (Pred/Real) |")
    lineas.append("|---|---:|---:|---:|---:|")
    for pid, mp in pesos_info.get("metricas_por_proveedor", {}).items():
        mae_s = f"{mp['mae_mm_h']:.2f}" if mp.get("mae_mm_h") is not None else "N/D"
        ses_s = f"{mp['sesgo_ratio']:.2f}x" if mp.get("sesgo_ratio") is not None else "N/D"
        lineas.append(
            f"| {mp['nombre']} | {mp['peso_global']*100:.1f}% | {mp['peso_nnw']*100:.1f}% | {mae_s} | {ses_s} |"
        )

    lineas.extend(["", "## 5. Plan Priorizado de Mejoras para Alcanzar el 95%"])
    for idx, prop in enumerate(propuestas, start=1):
        lineas.extend(
            [
                f"### {idx}. [{prop['prioridad']}] {prop['area']}",
                f"- **Qué hemos detectado:** {prop['problema']}",
                f"- **Mejora propuesta:** {prop['accion_propuesta']}",
                f"- **Impacto estimado:** _{prop['impacto_esperado']}_",
                "",
            ]
        )

    contenido = "\n".join(lineas)
    INFORME_MEJORA_MD.write_text(contenido, encoding="utf-8")
    return contenido


def descomponer_errores_y_metricas_kayak(
    df_obs_caudal: pd.DataFrame,
    df_obs_meteo: pd.DataFrame,
    pesos_info: dict,
) -> tuple[dict, pd.DataFrame]:
    """
    Analiza todos los pares (predicción pasada vs. caudal real observado), construye
    el diario día a día, separa Error Meteo vs. Error Hidrológico y genera el informe.
    """
    informe = {
        "actualizado_en": datetime.now().isoformat(timespec="seconds"),
        "objetivo_acierto_pct": OBJETIVO_ACIERTO_PCT,
        "n_horas_caudal_auditadas": 0,
        "n_dias_auditados": 0,
        "resumen_dias": {"exitos": 0, "aceptables": 0, "fracasos": 0},
        "mae_total_m3s": None,
        "rmse_total_m3s": None,
        "acierto_10m3s_pct": None,
        "matriz_confusion_10m3s": {"TP": 0, "FP_falsa_alarma": 0, "FN_bajada_perdida": 0, "TN": 0},
        "descomposicion_error": {
            "disponible": False,
            "n_horas_hindcast": 0,
            "mae_total_m3s": None,
            "mae_hidrologico_puro_m3s": None,
            "mae_meteorologico_atribuible_m3s": None,
            "pct_error_meteo": None,
            "pct_error_hidrologico": None,
            "diagnostico": "Aún no hay suficientes pares históricos (predicción pasada + observación real).",
        },
        "errores_picos_crecida": {
            "n_eventos": 0,
            "error_magnitud_pico_medio_m3s": None,
            "error_fase_pico_medio_h": None,
            "detalle": [],
        },
        "propuestas_mejora": [],
    }

    if not LOG_PREDICCIONES_CSV.exists() or len(df_obs_caudal) == 0:
        df_vacio = construir_diario_auditoria_diaria(pd.DataFrame(), df_obs_caudal, df_obs_meteo, {}, pesos_info)
        informe["propuestas_mejora"] = generar_propuestas_mejora(informe, df_vacio, pesos_info, len(df_obs_caudal))
        generar_informe_markdown(informe, df_vacio, pesos_info, informe["propuestas_mejora"])
        return informe, df_vacio

    log_df = pd.read_csv(LOG_PREDICCIONES_CSV)
    if len(log_df) == 0:
        df_vacio = construir_diario_auditoria_diaria(pd.DataFrame(), df_obs_caudal, df_obs_meteo, {}, pesos_info)
        informe["propuestas_mejora"] = generar_propuestas_mejora(informe, df_vacio, pesos_info, len(df_obs_caudal))
        generar_informe_markdown(informe, df_vacio, pesos_info, informe["propuestas_mejora"])
        return informe, df_vacio

    log_df["target_timestamp"] = pd.to_datetime(log_df["target_timestamp"])
    obs_q = df_obs_caudal.copy()
    obs_q["timestamp"] = pd.to_datetime(obs_q["timestamp"]).dt.floor("h")
    obs_q = obs_q.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp")

    cruce = pd.merge(
        log_df[log_df["horizon_h"] >= 1],
        obs_q[["timestamp", "caudal_real_m3s"]],
        left_on="target_timestamp",
        right_on="timestamp",
        how="inner",
    )
    if len(cruce) == 0:
        df_vacio = construir_diario_auditoria_diaria(pd.DataFrame(), obs_q, df_obs_meteo, {}, pesos_info)
        informe["propuestas_mejora"] = generar_propuestas_mejora(informe, df_vacio, pesos_info, len(obs_q))
        generar_informe_markdown(informe, df_vacio, pesos_info, informe["propuestas_mejora"])
        return informe, df_vacio

    y_real = cruce["caudal_real_m3s"].to_numpy(dtype=float)
    y_cal = cruce["caudal_pred_calibrado"].to_numpy(dtype=float)
    real_nav = y_real >= UMBRAL_KAYAK_M3S
    pred_nav = y_cal >= UMBRAL_KAYAK_M3S

    informe["n_horas_caudal_auditadas"] = int(len(cruce))
    informe["mae_total_m3s"] = round(float(np.mean(np.abs(y_real - y_cal))), 3)
    informe["rmse_total_m3s"] = round(float(np.sqrt(np.mean((y_real - y_cal) ** 2))), 3)
    informe["acierto_10m3s_pct"] = round(float(np.mean(real_nav == pred_nav) * 100.0), 2)
    informe["matriz_confusion_10m3s"] = {
        "TP": int(np.sum(real_nav & pred_nav)),
        "FP_falsa_alarma": int(np.sum((~real_nav) & pred_nav)),
        "FN_bajada_perdida": int(np.sum(real_nav & (~pred_nav))),
        "TN": int(np.sum((~real_nav) & (~pred_nav))),
    }

    # Picos por ejecución
    eventos_pico = []
    for run_ts, grp in cruce.groupby("run_timestamp"):
        if len(grp) < 4:
            continue
        grp = grp.sort_values("target_timestamp")
        max_real = float(grp["caudal_real_m3s"].max())
        max_pred = float(grp["caudal_pred_calibrado"].max())
        if max(max_real, max_pred) < 8.0:
            continue
        t_real = grp.loc[grp["caudal_real_m3s"].idxmax(), "target_timestamp"]
        t_pred = grp.loc[grp["caudal_pred_calibrado"].idxmax(), "target_timestamp"]
        eventos_pico.append(
            {
                "run_timestamp": str(run_ts),
                "pico_real_m3s": round(max_real, 2),
                "pico_pred_m3s": round(max_pred, 2),
                "error_magnitud_m3s": round(max_pred - max_real, 2),
                "error_fase_h": round(float((t_pred - t_real).total_seconds() / 3600.0), 1),
            }
        )
    if eventos_pico:
        informe["errores_picos_crecida"] = {
            "n_eventos": len(eventos_pico),
            "error_magnitud_pico_medio_m3s": round(
                float(np.mean([abs(e["error_magnitud_m3s"]) for e in eventos_pico])), 2
            ),
            "error_fase_pico_medio_h": round(
                float(np.mean([abs(e["error_fase_h"]) for e in eventos_pico])), 1
            ),
            "detalle": eventos_pico[-10:],
        }

    # Hindcast con lluvia real para separar Error Meteorológico vs. Hidrológico
    hindcast_por_ts = {}
    if MODELO_PKL.exists() and len(df_obs_meteo) >= 48:
        try:
            paquete = joblib.load(MODELO_PKL)
            modelo = paquete["modelo"]
            feature_cols = paquete["feature_cols"]
            df_m_feat = preparar_variables_meteo(df_obs_meteo)
            mapa_obs_q = dict(zip(obs_q["timestamp"], obs_q["caudal_real_m3s"]))

            err_hidro_list, err_meteo_list, err_tot_list = [], [], []
            for run_ts, grp in cruce.groupby("run_timestamp"):
                grp = grp.sort_values("target_timestamp")
                t_ini = grp["target_timestamp"].iloc[0] - pd.Timedelta(hours=1)
                t_fin = grp["target_timestamp"].iloc[-1]
                bloque_m = df_m_feat[
                    (df_m_feat["timestamp"] > t_ini) & (df_m_feat["timestamp"] <= t_fin)
                ].reset_index(drop=True)
                if len(bloque_m) < 3:
                    continue

                q0 = float(grp["caudal_q0_inicial"].iloc[0])
                hist_q = [float(mapa_obs_q.get(t_ini - pd.Timedelta(hours=k), q0)) for k in range(23, -1, -1)]
                q_hind = predecir_recursivo_72h(modelo, bloque_m, hist_q, feature_cols)
                mapa_hind = dict(zip(bloque_m["timestamp"], q_hind))
                hindcast_por_ts.update(mapa_hind)

                for _, row in grp.iterrows():
                    ts_t = row["target_timestamp"]
                    if ts_t not in mapa_hind:
                        continue
                    q_r = float(row["caudal_real_m3s"])
                    q_p = float(row["caudal_pred_raw"])
                    q_h = float(mapa_hind[ts_t])
                    err_tot_list.append(abs(q_r - q_p))
                    err_hidro_list.append(abs(q_r - q_h))
                    err_meteo_list.append(abs(q_p - q_h))

            if len(err_tot_list) >= 3:
                mae_tot = float(np.mean(err_tot_list))
                mae_hidro = float(np.mean(err_hidro_list))
                mae_meteo = float(np.mean(err_meteo_list))
                suma_comp = max(mae_hidro + mae_meteo, 1e-6)
                pct_meteo = round(mae_meteo / suma_comp * 100.0, 1)
                pct_hidro = round(mae_hidro / suma_comp * 100.0, 1)

                if pct_meteo > 55.0:
                    diag = (
                        f"El {pct_meteo:.0f}% del error viene de la previsión de lluvia: "
                        "la ponderación dinámica de los 5 proveedores meteo es la palanca prioritaria."
                    )
                elif pct_hidro > 55.0:
                    diag = (
                        f"El {pct_hidro:.0f}% del error es hidrológico (lluvia -> caudal): "
                        "conviene reentrenar LightGBM con las horas reales acumuladas de C8Z1."
                    )
                else:
                    diag = "Errores equilibrados entre previsión meteorológica y respuesta hidrológica."

                informe["descomposicion_error"] = {
                    "disponible": True,
                    "n_horas_hindcast": int(len(err_tot_list)),
                    "mae_total_m3s": round(mae_tot, 3),
                    "mae_hidrologico_puro_m3s": round(mae_hidro, 3),
                    "mae_meteorologico_atribuible_m3s": round(mae_meteo, 3),
                    "pct_error_meteo": pct_meteo,
                    "pct_error_hidrologico": pct_hidro,
                    "diagnostico": diag,
                }
        except Exception as exc:
            informe["descomposicion_error"]["diagnostico"] = f"No se pudo completar hindcast: {exc}"

    # Construir Diario Día a Día + Propuestas + Informe Markdown
    df_diario = construir_diario_auditoria_diaria(cruce, obs_q, df_obs_meteo, hindcast_por_ts, pesos_info)
    informe["n_dias_auditados"] = int(len(df_diario))
    if len(df_diario) > 0:
        informe["resumen_dias"] = {
            "exitos": int((df_diario["veredicto"] == "ÉXITO").sum()),
            "aceptables": int((df_diario["veredicto"] == "ACEPTABLE").sum()),
            "fracasos": int((df_diario["veredicto"] == "FRACASO").sum()),
        }

    propuestas = generar_propuestas_mejora(informe, df_diario, pesos_info, len(obs_q))
    informe["propuestas_mejora"] = propuestas
    generar_informe_markdown(informe, df_diario, pesos_info, propuestas)
    return informe, df_diario


def reentrenar_con_nuevas_observaciones(df_obs_caudal: pd.DataFrame, df_obs_meteo: pd.DataFrame) -> dict:
    """
    Añade las nuevas horas 100% reales de C8Z1 + meteo observada al dataset maestro
    y reentrena LightGBM (con peso 3.0x automático para estas horas reales).
    """
    if len(df_obs_caudal) < 12 or len(df_obs_meteo) < 12:
        msg = "Se necesitan al menos 12 horas reales nuevas para reentrenamiento incremental."
        print(f"[AVISO] {msg}")
        return {"ok": False, "mensaje": msg}

    obs_q = df_obs_caudal.copy()
    obs_q["timestamp"] = pd.to_datetime(obs_q["timestamp"]).dt.floor("h")
    obs_q = obs_q.drop_duplicates(subset=["timestamp"], keep="last")
    obs_m = df_obs_meteo.copy()
    obs_m["timestamp"] = pd.to_datetime(obs_m["timestamp"]).dt.floor("h")

    nuevas = pd.merge(
        obs_q[["timestamp", "caudal_real_m3s"]].rename(columns={"caudal_real_m3s": "caudal_m3s"}),
        obs_m,
        on="timestamp",
        how="inner",
    )
    if len(nuevas) == 0:
        msg = "No hubo coincidencia temporal entre observaciones de caudal y meteo reciente."
        print(f"[AVISO] {msg}")
        return {"ok": False, "mensaje": msg}

    nuevas["fuente_datos"] = "observacion_real_incremental_C8Z1"
    if DATASET_MAESTRO_PARQUET.exists():
        maestro = pd.read_parquet(DATASET_MAESTRO_PARQUET)
        maestro["timestamp"] = pd.to_datetime(maestro["timestamp"])
        comb = pd.concat([maestro, nuevas], ignore_index=True)
        comb = comb.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
    else:
        comb = nuevas.sort_values("timestamp").reset_index(drop=True)

    comb.to_parquet(DATASET_MAESTRO_PARQUET, index=False)
    comb.to_csv(DATASET_MAESTRO_CSV, index=False)
    print(f"[OK] Incorporadas {len(nuevas)} horas 100% reales al dataset maestro (peso 3.0x). Reentrenando LightGBM...")
    res_train = entrenar()
    return {"ok": True, "n_horas_nuevas": int(len(nuevas)), "metricas": res_train}


def ejecutar_auditoria(
    sincronizar_dfg: bool = False,
    importar_csv: Optional[Path] = None,
    reentrenar: bool = False,
    sin_internet: bool = False,
) -> dict:
    asegurar_directorios()

    if sincronizar_dfg and not sin_internet:
        dfg = descargar_c8z1_tiempo_real()
        if dfg["ok"] and len(dfg["serie_horaria"]) > 0:
            guardar_observaciones_en_bloque(dfg["serie_horaria"], origen="gipuzkoa_eus_realtime_10min")
            print(
                f"[OK] Sincronizadas {len(dfg['serie_horaria'])} horas reales de C8Z1 desde gipuzkoa.eus "
                f"(Q0={dfg['caudal_actual']:.3f} m³/s | pluv día={dfg['pluv_acum_dia_mm']} mm)."
            )

    if importar_csv is not None:
        df_imp = cargar_caudal_horario_csv(Path(importar_csv))
        guardar_observaciones_en_bloque(df_imp, origen=f"import_csv:{Path(importar_csv).name}")
        print(f"[OK] Importadas {len(df_imp)} horas reales de {importar_csv}.")

    obs_q = pd.read_csv(OBS_REALES_CSV) if OBS_REALES_CSV.exists() else pd.DataFrame()

    df_obs_meteo = pd.DataFrame()
    if not sin_internet:
        try:
            df_obs_meteo = obtener_meteo_observada_reciente(past_days=16)
        except Exception as exc:
            print(f"[AVISO] No se pudo obtener meteo observada reciente: {exc}")

    pesos_info = auditar_proveedores_y_actualizar_pesos(df_obs_meteo, obs_q)
    informe, df_diario = descomponer_errores_y_metricas_kayak(obs_q, df_obs_meteo, pesos_info)
    informe["proveedores_meteo"] = pesos_info

    AUDITORIA_ERRORES_JSON.write_text(json.dumps(informe, indent=2, ensure_ascii=False), encoding="utf-8")

    if reentrenar:
        informe["reentrenamiento"] = reentrenar_con_nuevas_observaciones(obs_q, df_obs_meteo)

    print("=" * 74)
    print("AUDITORÍA DIARIA DE ÉXITOS/FRACASOS Y PLAN AL 95% — LEITZARAN C8Z1")
    print("=" * 74)
    print(
        f"  Días auditados   : {informe['n_dias_auditados']} "
        f"(Éxitos={informe['resumen_dias']['exitos']} | "
        f"Aceptables={informe['resumen_dias']['aceptables']} | "
        f"Fracasos={informe['resumen_dias']['fracasos']})"
    )
    print(f"  Acierto >10 m³/s : {informe.get('acierto_10m3s_pct')}% (objetivo: 95.0%)")
    print(f"[GUARDADO] Diario CSV : {DIARIO_AUDITORIA_CSV}")
    print(f"[GUARDADO] Informe MD : {INFORME_MEJORA_MD}")
    print(f"[GUARDADO] JSON       : {AUDITORIA_ERRORES_JSON}")
    return informe


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Auditoría diaria de éxitos/fracasos, informe de mejora al 95% y reentrenamiento incremental."
    )
    parser.add_argument("--sincronizar-dfg", action="store_true", help="Descarga hoy C8Z1 desde gipuzkoa.eus.")
    parser.add_argument("--importar-c8z1", type=str, default=None, help="Importa CSV horario oficial de C8Z1.")
    parser.add_argument("--reentrenar", action="store_true", help="Reentrena LightGBM con horas reales (peso 3.0x).")
    parser.add_argument("--sin-internet", action="store_true", help="Solo datos locales.")
    args = parser.parse_args()

    ejecutar_auditoria(
        sincronizar_dfg=args.sincronizar_dfg,
        importar_csv=Path(args.importar_c8z1) if args.importar_c8z1 else None,
        reentrenar=args.reentrenar,
        sin_internet=args.sin_internet,
    )


if __name__ == "__main__":
    main()
