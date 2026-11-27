"""
Entrenamiento y validación temporal del modelo predictivo horario del río Leitzaran (C8Z1).

Características clave:
  - Target físico en espacio log-diferencial: Δlog1p(Q_t) = log1p(Q_t) - log1p(Q_{t-1}),
    que garantiza caudales positivos, evita deriva explosiva en horizontes de 72h y
    equilibra la precisión entre estiaje, umbral de 10 m³/s y grandes avenidas.
  - Ponderación extra de muestras en la zona operativa crítica (5 - 25 m³/s) para
    maximizar la precisión en el umbral navegable de kayak (10 m³/s).
  - Validación cruzada temporal estricta (TimeSeriesSplit) + evaluación recursiva real
    a horizontes +6h, +24h, +48h y +72h en el bloque holdout más reciente.
  - Guarda el modelo y sus metadatos en `modelos/modelo_leitzaran.pkl` y las métricas
    en `modelos/metricas_entrenamiento.json`.

Uso:
  python entrenar_modelo.py
"""
from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings("ignore")

from config import (
    DATASET_MAESTRO_CSV,
    DATASET_MAESTRO_PARQUET,
    HORIZONTE_HORAS,
    METRICAS_JSON,
    MODELO_PKL,
    UMBRAL_KAYAK_M3S,
    asegurar_directorios,
)
from features import (
    agregar_variables_caudal,
    construir_vector_paso_recursivo,
    obtener_columnas_features,
    preparar_variables_meteo,
)

try:
    import lightgbm as lgb

    TIENE_LGBM = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor

    TIENE_LGBM = False


def crear_regresor(seed: int = 42):
    """Instancia LightGBM (preferido) o HistGradientBoostingRegressor como fallback."""
    if TIENE_LGBM:
        return lgb.LGBMRegressor(
            n_estimators=550,
            learning_rate=0.035,
            num_leaves=47,
            max_depth=8,
            min_child_samples=35,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    return HistGradientBoostingRegressor(
        max_iter=400,
        learning_rate=0.04,
        max_leaf_nodes=47,
        min_samples_leaf=35,
        l2_regularization=2.0,
        random_state=seed,
    )


def calcular_nse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Nash-Sutcliffe Efficiency (estándar en hidrología; 1.0 = perfecto)."""
    num = np.sum((y_true - y_pred) ** 2)
    den = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - num / max(den, 1e-9))


def calcular_metricas_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calcula MAE, RMSE, R2, NSE y métricas de clasificación para umbral >= 10 m³/s."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    real_nav = (y_true >= UMBRAL_KAYAK_M3S).astype(int)
    pred_nav = (y_pred >= UMBRAL_KAYAK_M3S).astype(int)

    return {
        "mae_m3s": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse_m3s": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "nse": round(calcular_nse(y_true, y_pred), 4),
        "acierto_10m3s_pct": round(float(accuracy_score(real_nav, pred_nav) * 100.0), 2),
        "precision_10m3s_pct": round(float(precision_score(real_nav, pred_nav, zero_division=0) * 100.0), 2),
        "recall_10m3s_pct": round(float(recall_score(real_nav, pred_nav, zero_division=0) * 100.0), 2),
        "f1_10m3s_pct": round(float(f1_score(real_nav, pred_nav, zero_division=0) * 100.0), 2),
        "n_muestras": int(len(y_true)),
        "positivos_reales_10m3s": int(real_nav.sum()),
    }


def predecir_recursivo_72h(
    modelo,
    df_meteo_futuro: pd.DataFrame,
    historial_q_inicial: list[float],
    feature_cols: list[str],
    q_min: float = 0.25,
    q_max: float = 250.0,
) -> np.ndarray:
    """
    Ejecuta el rollout recursivo paso a paso (t+1 .. t+H) actualizando los lags
    de caudal con cada predicción horaria.
    """
    hist = [float(x) for x in historial_q_inicial]
    if len(hist) < 24:
        hist = [hist[0]] * (24 - len(hist)) + hist

    preds = np.zeros(len(df_meteo_futuro), dtype=float)
    registros_meteo = df_meteo_futuro.to_dict(orient="records")

    for i, m_row in enumerate(registros_meteo):
        x_vec = construir_vector_paso_recursivo(m_row, hist, feature_cols).reshape(1, -1)
        delta_log = float(modelo.predict(x_vec)[0])
        # Limitar saltos horarios extremos no físicos
        delta_log = float(np.clip(delta_log, -0.55, 0.95))
        q_prev = hist[-1]
        q_next = float(np.expm1(max(0.0, np.log1p(max(q_prev, 0.0)) + delta_log)))
        q_next = float(np.clip(q_next, q_min, q_max))
        preds[i] = q_next
        hist.append(q_next)

    return preds


def evaluar_rollout_multihorizonte(
    modelo,
    df_eval: pd.DataFrame,
    feature_cols: list[str],
    paso_arranque_h: int = 24,
    max_ventanas: int = 120,
) -> tuple[dict, dict]:
    """
    Evalúa el modelo en simulación operativa REAL a +6h, +24h, +48h y +72h
    sobre el bloque holdout más reciente (usando solo Q0 y lags pasados al inicio).
    Devuelve:
      - metricas_por_horizonte: dict con métricas en +6h, +24h, +48h, +72h y globales 1-72h
      - bandas_error_relativo: cuantiles p10/p90 del error relativo por horizonte para graficar incertidumbre
    """
    horizontes_clave = [6, 24, 48, 72]
    acum = {h: {"y_true": [], "y_pred": []} for h in horizontes_clave}
    todos_true, todos_pred = [], []
    err_por_h = {h: [] for h in range(1, HORIZONTE_HORAS + 1)}

    n = len(df_eval)
    indices_inicio = list(range(24, n - HORIZONTE_HORAS, paso_arranque_h))
    if len(indices_inicio) > max_ventanas:
        # Submuestreo uniforme cubriendo todo el tramo de test
        idx_sel = np.linspace(0, len(indices_inicio) - 1, max_ventanas, dtype=int)
        indices_inicio = [indices_inicio[k] for k in idx_sel]

    caudales = df_eval["caudal_m3s"].to_numpy(dtype=float)

    for idx in indices_inicio:
        hist_ini = caudales[idx - 24 : idx].tolist()
        bloque_fut = df_eval.iloc[idx : idx + HORIZONTE_HORAS]
        y_real = caudales[idx : idx + HORIZONTE_HORAS]
        y_hat = predecir_recursivo_72h(modelo, bloque_fut, hist_ini, feature_cols)

        todos_true.extend(y_real.tolist())
        todos_pred.extend(y_hat.tolist())

        for h in horizontes_clave:
            acum[h]["y_true"].append(y_real[h - 1])
            acum[h]["y_pred"].append(y_hat[h - 1])

        for h in range(1, HORIZONTE_HORAS + 1):
            err_por_h[h].append(float(y_real[h - 1] - y_hat[h - 1]))

    metricas_h = {
        "global_1_72h": calcular_metricas_dict(np.array(todos_true), np.array(todos_pred))
    }
    for h in horizontes_clave:
        metricas_h[f"+{h}h"] = calcular_metricas_dict(
            np.array(acum[h]["y_true"]), np.array(acum[h]["y_pred"])
        )

    bandas = {}
    for h in range(1, HORIZONTE_HORAS + 1):
        arr = np.array(err_por_h[h], dtype=float)
        bandas[str(h)] = {
            "p10_m3s": round(float(np.percentile(arr, 10)), 3),
            "p90_m3s": round(float(np.percentile(arr, 90)), 3),
            "mae_m3s": round(float(np.mean(np.abs(arr))), 3),
        }

    return metricas_h, bandas


def cargar_dataset_maestro() -> pd.DataFrame:
    if DATASET_MAESTRO_PARQUET.exists():
        return pd.read_parquet(DATASET_MAESTRO_PARQUET)
    if DATASET_MAESTRO_CSV.exists():
        return pd.read_csv(DATASET_MAESTRO_CSV, parse_dates=["timestamp"])
    raise FileNotFoundError(
        "No se encontró el dataset maestro. Ejecuta primero: python datos_historicos/ingestar_datos.py"
    )


def entrenar() -> dict:
    asegurar_directorios()
    print("=" * 72)
    print("ENTRENAMIENTO MODELO HIDROLÓGICO RÍO LEITZARAN (C8Z1)")
    print("=" * 72)

    df_raw = cargar_dataset_maestro()
    fuente_datos = str(df_raw["fuente_datos"].iloc[0]) if "fuente_datos" in df_raw.columns else "desconocida"
    print(f"[INFO] Dataset cargado: {len(df_raw):,} registros horarios | Fuente: {fuente_datos}")

    # Ingeniería de variables hidrológicas compartida
    df = preparar_variables_meteo(df_raw)
    df = agregar_variables_caudal(df, col_caudal="caudal_m3s")

    # Target log-diferencial: Δlog1p(Q_t) = log1p(Q_t) - log1p(Q_{t-1})
    df["target_delta_log"] = np.log1p(df["caudal_m3s"].clip(lower=0.0)) - np.log1p(
        df["caudal_lag_1h"].clip(lower=0.0)
    )

    feature_cols = obtener_columnas_features()
    # Descartamos primeros 15 días (360h) para que saturacion_15d_mm esté 100% inicializada
    df_model = df.iloc[360:].dropna(subset=feature_cols + ["target_delta_log"]).reset_index(drop=True)
    print(f"[INFO] Muestras válidas tras warm-up de 15 días: {len(df_model):,} horas | Features: {len(feature_cols)}")

    X = df_model[feature_cols].to_numpy(dtype=float)
    y = df_model["target_delta_log"].to_numpy(dtype=float)
    q_real_all = df_model["caudal_m3s"].to_numpy(dtype=float)
    q_prev_all = df_model["caudal_lag_1h"].to_numpy(dtype=float)

    # Pesos de muestra: énfasis extra en la zona operativa 5 - 35 m³/s (umbral kayak 10 m³/s)
    # y peso 3.0x a las observaciones horarias 100% reales capturadas en tiempo real de DFG C8Z1
    sample_weights = np.where((q_real_all >= 5.0) & (q_real_all <= 35.0), 1.6, 1.0)
    sample_weights = np.where(q_real_all > 35.0, 1.3, sample_weights)
    if "fuente_datos" in df_model.columns:
        es_real_horario = df_model["fuente_datos"].astype(str).str.contains(
            "observacion_real_incremental|oficial_horario", case=False, na=False
        ).to_numpy()
        sample_weights = np.where(es_real_horario, sample_weights * 3.0, sample_weights)
        if int(es_real_horario.sum()) > 0:
            print(f"[INFO] Peso 3.0x aplicado a {int(es_real_horario.sum()):,} horas 100% reales de C8Z1.")

    # 1) Validación Cruzada Temporal (TimeSeriesSplit, 5 folds)
    tscv = TimeSeriesSplit(n_splits=5)
    cv_folds = []
    print("\n[1/3] Validación Cruzada Temporal (TimeSeriesSplit - 5 folds, horizonte +1h):")
    for fold_idx, (tr_idx, va_idx) in enumerate(tscv.split(X), start=1):
        mod_cv = crear_regresor(seed=42 + fold_idx)
        if TIENE_LGBM:
            mod_cv.fit(
                X[tr_idx],
                y[tr_idx],
                sample_weight=sample_weights[tr_idx],
                eval_set=[(X[va_idx], y[va_idx])],
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
        else:
            mod_cv.fit(X[tr_idx], y[tr_idx], sample_weight=sample_weights[tr_idx])

        delta_hat = mod_cv.predict(X[va_idx])
        q_hat = np.expm1(np.maximum(0.0, np.log1p(np.maximum(q_prev_all[va_idx], 0.0)) + delta_hat))
        m_fold = calcular_metricas_dict(q_real_all[va_idx], q_hat)
        m_fold["fold"] = fold_idx
        cv_folds.append(m_fold)
        print(
            f"  Fold {fold_idx}: MAE={m_fold['mae_m3s']:.3f} m³/s | "
            f"RMSE={m_fold['rmse_m3s']:.3f} m³/s | NSE={m_fold['nse']:.4f} | "
            f"Acierto >10 m³/s={m_fold['acierto_10m3s_pct']:.2f}% (F1={m_fold['f1_10m3s_pct']:.1f}%)"
        )

    cv_resumen = {
        "mae_m3s": round(float(np.mean([f["mae_m3s"] for f in cv_folds])), 4),
        "rmse_m3s": round(float(np.mean([f["rmse_m3s"] for f in cv_folds])), 4),
        "nse": round(float(np.mean([f["nse"] for f in cv_folds])), 4),
        "acierto_10m3s_pct": round(float(np.mean([f["acierto_10m3s_pct"] for f in cv_folds])), 2),
        "f1_10m3s_pct": round(float(np.mean([f["f1_10m3s_pct"] for f in cv_folds])), 2),
    }

    # 2) Evaluación realista recursiva +6h / +24h / +48h / +72h en último 15% temporal (holdout estricto)
    print("\n[2/3] Evaluación operativa multi-horizonte recursiva (+6h, +24h, +48h, +72h) en holdout:")
    corte = int(len(df_model) * 0.85)
    mod_holdout = crear_regresor(seed=100)
    mod_holdout.fit(X[:corte], y[:corte], sample_weight=sample_weights[:corte])

    df_holdout = df_model.iloc[corte:].reset_index(drop=True)
    metricas_rollout, bandas_error = evaluar_rollout_multihorizonte(
        mod_holdout, df_holdout, feature_cols, paso_arranque_h=24, max_ventanas=120
    )
    for clave in ("+6h", "+24h", "+48h", "+72h", "global_1_72h"):
        m = metricas_rollout[clave]
        print(
            f"  Horizonte {clave:>12}: MAE={m['mae_m3s']:.3f} m³/s | "
            f"RMSE={m['rmse_m3s']:.3f} m³/s | NSE={m['nse']:.4f} | "
            f"Acierto >10 m³/s={m['acierto_10m3s_pct']:.2f}% (F1={m['f1_10m3s_pct']:.1f}%)"
        )

    # 3) Entrenamiento del modelo final con el 100% de los datos históricos disponibles
    print("\n[3/3] Entrenando modelo definitivo con el 100% del histórico...")
    modelo_final = crear_regresor(seed=42)
    modelo_final.fit(X, y, sample_weight=sample_weights)

    # Importancia de variables
    importancias = {}
    if hasattr(modelo_final, "feature_importances_"):
        raw_imp = modelo_final.feature_importances_
        total_imp = float(np.sum(raw_imp)) or 1.0
        pares = sorted(
            zip(feature_cols, (raw_imp / total_imp * 100.0).tolist()),
            key=lambda kv: kv[1],
            reverse=True,
        )
        importancias = {k: round(v, 2) for k, v in pares[:20]}
        print("\nTop 10 variables más influyentes:")
        for k, v in pares[:10]:
            print(f"  - {k:<28}: {v:5.2f}%")

    # Guardar artefacto del modelo
    paquete_modelo = {
        "modelo": modelo_final,
        "algoritmo": "LightGBM" if TIENE_LGBM else "HistGradientBoostingRegressor",
        "feature_cols": feature_cols,
        "umbral_kayak_m3s": UMBRAL_KAYAK_M3S,
        "fecha_entrenamiento": datetime.now().isoformat(timespec="seconds"),
        "fuente_datos": fuente_datos,
        "n_horas_entrenamiento": int(len(df_model)),
        "rango_fechas": [
            str(df_model["timestamp"].min()),
            str(df_model["timestamp"].max()),
        ],
        "bandas_error_horizonte": bandas_error,
        "metricas_cv_1h": cv_resumen,
        "metricas_rollout": metricas_rollout,
    }
    joblib.dump(paquete_modelo, MODELO_PKL)

    resumen_json = {
        "algoritmo": paquete_modelo["algoritmo"],
        "fecha_entrenamiento": paquete_modelo["fecha_entrenamiento"],
        "fuente_datos": fuente_datos,
        "n_horas_entrenamiento": paquete_modelo["n_horas_entrenamiento"],
        "rango_fechas": paquete_modelo["rango_fechas"],
        "metricas_cv_1h": cv_resumen,
        "folds_cv_1h": cv_folds,
        "metricas_rollout": metricas_rollout,
        "top_feature_importances_pct": importancias,
    }
    METRICAS_JSON.write_text(json.dumps(resumen_json, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"[GUARDADO] Modelo entrenado : {MODELO_PKL}")
    print(f"[GUARDADO] Métricas JSON    : {METRICAS_JSON}")
    print("=" * 72)
    return resumen_json


if __name__ == "__main__":
    entrenar()
