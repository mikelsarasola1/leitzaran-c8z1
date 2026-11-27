"""
Extractor oficial en tiempo real de la estación de aforo C8Z1 (LEITZARAN)
desde el portal hidrológico de la Diputación Foral de Gipuzkoa (gipuzkoa.eus).

Extrae la tabla diezminutal oficial del día en curso (Hora GMT, Nivel m, Caudal m³/s,
Pluviometría l/m²), convierte GMT -> Europe/Madrid y genera tanto el último dato
instantáneo (Q0) como la serie horaria real de las últimas horas para inicializar los
lags de caudal y alimentar el bucle de auditoría/autocalibración.
"""
from __future__ import annotations

import re
from typing import Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup

from config import DFG_PORTLET_ID, DFG_URL_TIEMPO_REAL, TIMEZONE


def _parsear_float(txt: str) -> Optional[float]:
    txt = txt.strip().replace(",", ".")
    if not txt or txt in ("-", "--", "N/D", "null"):
        return None
    try:
        return float(txt)
    except ValueError:
        return None


def descargar_c8z1_tiempo_real(timeout: int = 18) -> dict:
    """
    Consulta el portlet oficial de DFG para la estación C8Z1 (LEITZARAN).

    Devuelve un dict con:
      - ok (bool)
      - caudal_actual (float | None): último caudal diezminutal válido (m³/s)
      - timestamp_ultimo (pd.Timestamp | None): hora local Europe/Madrid del último dato
      - nivel_actual_m (float | None): último nivel en metros
      - pluv_acum_dia_mm (float | None): lluvia acumulada en C8Z1 ese día
      - serie_10min (pd.DataFrame): tabla diezminutal completa en hora local
      - serie_horaria (pd.DataFrame): agregada a hora exacta (caudal medio, pluv suma)
      - error (str | None)
    """
    resultado = {
        "ok": False,
        "caudal_actual": None,
        "timestamp_ultimo": None,
        "nivel_actual_m": None,
        "pluv_acum_dia_mm": None,
        "serie_10min": pd.DataFrame(),
        "serie_horaria": pd.DataFrame(),
        "error": None,
    }

    params = {
        "p_p_id": DFG_PORTLET_ID,
        "p_p_lifecycle": "0",
        "p_p_state": "normal",
        "p_p_mode": "view",
        f"_{DFG_PORTLET_ID}_view": "datosTiempoReal",
        f"_{DFG_PORTLET_ID}_idEstacion": "C8Z1",
        f"_{DFG_PORTLET_ID}_nameEstacion": "LEITZARAN",
        f"_{DFG_PORTLET_ID}_tipoEstacion": "Caudal y Calidad",
    }
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/125.0 Safari/537.36"
        )
    }

    try:
        resp = requests.get(DFG_URL_TIEMPO_REAL, params=params, headers=headers, timeout=timeout)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        portlet = soup.find(id=re.compile(r"0GhC6J69712o")) or soup

        # Extraer fecha oficial mostrada en el input del portlet (DD/MM/YYYY)
        fecha_base = None
        for inp in portlet.find_all("input"):
            val = (inp.get("value") or "").strip()
            if re.match(r"^\d{2}/\d{2}/\d{4}$", val):
                fecha_base = pd.to_datetime(val, format="%d/%m/%Y")
                break
        if fecha_base is None:
            fecha_base = pd.Timestamp.utcnow().normalize().tz_localize(None)

        registros = []
        patron_hora = re.compile(r"^(\d{2}):(\d{2})$")
        for tr in portlet.find_all("tr"):
            celdas = [td.get_text(strip=True) for td in tr.find_all(["th", "td"])]
            if len(celdas) < 4:
                continue
            m_h = patron_hora.match(celdas[0])
            if not m_h:
                continue

            hh, mm = int(m_h.group(1)), int(m_h.group(2))
            nivel = _parsear_float(celdas[1])
            caudal = _parsear_float(celdas[2])
            pluv = _parsear_float(celdas[3])
            if caudal is None or caudal < 0.0:
                continue

            # La tabla de DFG viene en GMT (UTC) -> convertir a hora local Europe/Madrid
            ts_utc = pd.Timestamp(
                year=fecha_base.year,
                month=fecha_base.month,
                day=fecha_base.day,
                hour=hh,
                minute=mm,
                tz="UTC",
            )
            ts_local = ts_utc.tz_convert(TIMEZONE).tz_localize(None)

            registros.append(
                {
                    "timestamp": ts_local,
                    "nivel_m": nivel,
                    "caudal_m3s": caudal,
                    "pluv_c8z1_mm": pluv if pluv is not None else 0.0,
                }
            )

        if not registros:
            resultado["error"] = "No se encontraron filas diezminutales válidas en el portlet C8Z1."
            return resultado

        df_10m = pd.DataFrame(registros).drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        ultimo = df_10m.iloc[-1]

        # Agregación horaria limpia (media de caudal, suma de lluvia)
        df_h = df_10m.copy()
        df_h["timestamp"] = df_h["timestamp"].dt.floor("h")
        df_horaria = (
            df_h.groupby("timestamp", as_index=False)
            .agg(
                caudal_real_m3s=("caudal_m3s", "mean"),
                nivel_m=("nivel_m", "mean"),
                pluv_c8z1_mm=("pluv_c8z1_mm", "sum"),
                n_muestras=("caudal_m3s", "count"),
            )
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        df_horaria["caudal_real_m3s"] = df_horaria["caudal_real_m3s"].round(3)
        df_horaria["pluv_c8z1_mm"] = df_horaria["pluv_c8z1_mm"].round(2)

        resultado.update(
            {
                "ok": True,
                "caudal_actual": round(float(ultimo["caudal_m3s"]), 3),
                "timestamp_ultimo": ultimo["timestamp"],
                "nivel_actual_m": round(float(ultimo["nivel_m"]), 3) if pd.notna(ultimo["nivel_m"]) else None,
                "pluv_acum_dia_mm": round(float(df_10m["pluv_c8z1_mm"].sum()), 2),
                "serie_10min": df_10m,
                "serie_horaria": df_horaria,
            }
        )
        return resultado

    except Exception as exc:
        resultado["error"] = str(exc)
        return resultado


if __name__ == "__main__":
    res = descargar_c8z1_tiempo_real()
    if res["ok"]:
        print(
            f"[OK] C8Z1 tiempo real: Q0={res['caudal_actual']:.3f} m³/s "
            f"(nivel={res['nivel_actual_m']} m) a las {res['timestamp_ultimo']} | "
            f"Horas recibidas: {len(res['serie_horaria'])} | "
            f"Pluv C8Z1 día: {res['pluv_acum_dia_mm']} mm"
        )
        print(res["serie_horaria"].tail(6).to_string(index=False))
    else:
        print(f"[ERROR] {res['error']}")
