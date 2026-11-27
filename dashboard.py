"""
Dashboard moderno, limpio e intuitivo (Streamlit + Plotly) para la predicción
horaria de caudal del río Leitzaran — Estación C8Z1 (DFG).

Ejecución:
  streamlit run dashboard.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from analisis_laderas import (
    AFLUENTES,
    CAUCE_PRINCIPAL,
    DIVISORIA_CUENCA,
    ESTACION_C8Z1,
    LADERAS_LEITZARAN,
    calcular_aportes_por_ladera,
    obtener_lluvia_4_laderas,
    simular_escenario_laderas,
)
from auditar_errores import OBJETIVO_ACIERTO_PCT, ejecutar_auditoria
from config import (
    AUDITORIA_ERRORES_JSON,
    CALIBRACION_JSON,
    CAUDAL_DIARIO_REAL_CSV,
    DIARIO_AUDITORIA_CSV,
    INFORME_MEJORA_MD,
    LOG_PREDICCIONES_CSV,
    METRICAS_JSON,
    OBS_REALES_CSV,
    PESOS_PROVEEDORES_JSON,
    PROVEEDORES_METEO,
    ULTIMA_PREDICCION_CSV,
    UMBRAL_KAYAK_M3S,
)
from datos_historicos.ingestar_datos import parsear_matriz_diaria_dfg
from predecir_hoy import ejecutar_prediccion

st.set_page_config(
    page_title="Leitzaran C8Z1 · Previsión de Caudal",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Paleta moderna (sin naranja: turquesa intenso #0A9396 + neutros limpios)
COLOR_PRIMARY = "#0A9396"
COLOR_PRIMARY_DARK = "#0F766E"
COLOR_PRIMARY_LIGHT = "#2DD4BF"
COLOR_SUCCESS = "#059669"
COLOR_DANGER = "#E11D48"
COLOR_SLATE = "#475569"
COLOR_MUTED = "#94A3B8"
COLOR_GRID = "#EEF2F6"

COLORES_PROVEEDORES = {
    "meteofrance_arome": "#0A9396",
    "dwd_icon_eu": "#0284C7",
    "ecmwf_ifs": "#6366F1",
    "ukmo_unified": "#0D9488",
    "met_norway": "#10B981",
}

NOMBRES_CORTOS = {
    "meteofrance_arome": "AROME HD",
    "dwd_icon_eu": "ICON-EU",
    "ecmwf_ifs": "ECMWF",
    "ukmo_unified": "UK Met Office",
    "met_norway": "MET Norway",
}

DIAS_ES = {0: "Lun", 1: "Mar", 2: "Mié", 3: "Jue", 4: "Vie", 5: "Sáb", 6: "Dom"}


def inyectar_estilos() -> None:
    st.markdown(
        """
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

          html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: #0F172A;
          }

          /* Ocultar chrome ruidoso de Streamlit */
          #MainMenu { visibility: hidden; }
          footer { visibility: hidden; }
          header[data-testid="stHeader"] { background: rgba(248, 250, 252, 0.85); backdrop-filter: blur(8px); }

          .stApp { background-color: #F8FAFC; }
          .block-container { max-width: 1280px; padding-top: 2rem; padding-bottom: 3rem; }

          /* Sidebar limpia */
          section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
          }
          section[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }

          /* Hero Banner */
          .hero-card {
            border-radius: 16px;
            padding: 22px 26px;
            margin-bottom: 20px;
            border: 1px solid #E2E8F0;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 20px;
            flex-wrap: wrap;
          }
          .hero-go {
            background: linear-gradient(135deg, #F0FDFA 0%, #FFFFFF 65%);
            border-left: 5px solid #0A9396;
          }
          .hero-watch {
            background: linear-gradient(135deg, #F0F9FF 0%, #FFFFFF 65%);
            border-left: 5px solid #0284C7;
          }
          .hero-no {
            background: linear-gradient(135deg, #F8FAFC 0%, #FFFFFF 65%);
            border-left: 5px solid #64748B;
          }
          .hero-eyebrow {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #0A9396;
            margin-bottom: 4px;
          }
          .hero-title {
            font-size: 1.45rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 6px 0;
            line-height: 1.25;
          }
          .hero-sub {
            font-size: 0.94rem;
            color: #475569;
            margin: 0;
          }
          .hero-pill {
            padding: 8px 16px;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 700;
            white-space: nowrap;
          }
          .pill-go { background: #0A9396; color: #FFFFFF; }
          .pill-watch { background: #0284C7; color: #FFFFFF; }
          .pill-no { background: #E2E8F0; color: #334155; }

          /* Tarjetas KPI */
          .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 16px 18px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
            height: 100%;
          }
          .kpi-label {
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
            margin-bottom: 6px;
          }
          .kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0F172A;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
          }
          .kpi-accent { color: #0A9396; }
          .kpi-sub {
            font-size: 0.80rem;
            color: #64748B;
            margin-top: 6px;
          }

          /* Contenedores de sección limpios */
          .section-head {
            margin-top: 8px;
            margin-bottom: 4px;
            font-size: 1.08rem;
            font-weight: 700;
            color: #0F172A;
          }
          .section-desc {
            font-size: 0.86rem;
            color: #64748B;
            margin-bottom: 12px;
          }

          /* Tabs tipo píldora moderna */
          .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background: #EFF4F8;
            padding: 5px;
            border-radius: 12px;
            margin-top: 14px;
            margin-bottom: 18px;
          }
          .stTabs [data-baseweb="tab"] {
            border-radius: 9px;
            padding: 8px 18px;
            font-weight: 600;
            font-size: 0.88rem;
            color: #475569;
            background: transparent;
            border: none;
          }
          .stTabs [aria-selected="true"] {
            background: #FFFFFF !important;
            color: #0A9396 !important;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08);
          }
          .stTabs [data-baseweb="tab-highlight"] { display: none; }
          .stTabs [data-baseweb="tab-border"] { display: none; }

          /* Tarjetas de mejora y veredicto */
          .action-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 16px 18px;
            margin-bottom: 10px;
          }
          .tag-high { background: #FFE4E6; color: #BE123C; padding: 2px 9px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; }
          .tag-med { background: #E0F2FE; color: #0369A1; padding: 2px 9px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; }
          .tag-ok { background: #DCFCE7; color: #047857; padding: 2px 9px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; }

          /* Botones redondeados */
          .stButton > button {
            border-radius: 10px;
            font-weight: 600;
            padding-top: 0.52rem;
            padding-bottom: 0.52rem;
          }
          .stDownloadButton > button {
            border-radius: 10px;
            font-weight: 600;
          }

          /* Diseño adaptado a móvil (iPhone / Android) */
          @media (max-width: 768px) {
            .block-container { padding-top: 1rem; padding-left: 0.75rem; padding-right: 0.75rem; }
            .hero-card { padding: 16px 18px; gap: 12px; }
            .hero-title { font-size: 1.15rem; }
            .hero-sub { font-size: 0.85rem; }
            .kpi-card { padding: 12px 14px; margin-bottom: 8px; }
            .kpi-value { font-size: 1.35rem; }
            .stTabs [data-baseweb="tab"] { padding: 6px 10px; font-size: 0.80rem; }
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def cargar_json(ruta: Path) -> dict:
    if ruta.exists():
        try:
            return json.loads(ruta.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def formato_fecha_humana(ts: pd.Timestamp) -> str:
    return f"{DIAS_ES[ts.weekday()]} {ts.strftime('%d/%m · %H:%M')}"


def tarjeta_kpi(etiqueta: str, valor: str, sub: str, destacar: bool = False) -> None:
    cls = "kpi-value kpi-accent" if destacar else "kpi-value"
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">{etiqueta}</div>
          <div class="{cls}">{valor}</div>
          <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def estilo_base_plotly(fig: go.Figure, height: int = 380, bottom_margin: int = 85) -> go.Figure:
    fig.update_layout(
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", color="#334155", size=12),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#0F172A",
            font=dict(family="Inter, sans-serif", color="#FFFFFF", size=12),
        ),
        height=height,
        margin=dict(l=16, r=16, t=18, b=bottom_margin),
    )
    fig.update_xaxes(
        showgrid=False,
        showline=True,
        linecolor="#E2E8F0",
        tickfont=dict(color="#64748B", size=11),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=COLOR_GRID,
        gridwidth=1,
        zeroline=False,
        tickfont=dict(color="#64748B", size=11),
    )
    return fig


def main() -> None:
    inyectar_estilos()

    estado_cal = cargar_json(CALIBRACION_JSON)
    metricas_train = cargar_json(METRICAS_JSON)
    auditoria = cargar_json(AUDITORIA_ERRORES_JSON)
    pesos_prov = cargar_json(PESOS_PROVEEDORES_JSON)

    # =========================================================================
    # BARRA LATERAL LIMPIA
    # =========================================================================
    with st.sidebar:
        st.markdown("### 🌊 Leitzaran · C8Z1")
        st.caption("Estación oficial DFG · Umbral kayak **10 m³/s**")
        st.markdown("---")

        st.markdown("**Acciones rápidas**")
        usar_q_manual = st.toggle("Introducir caudal manual", value=False)
        q_manual = None
        q_hace_6h = None
        if usar_q_manual:
            q_manual = st.number_input("Caudal actual (m³/s)", 0.2, 250.0, 6.5, 0.1)
            if st.checkbox("Añadir caudal de hace 6h", value=False):
                q_hace_6h = st.number_input("Caudal hace 6h (m³/s)", 0.2, 250.0, 5.5, 0.1)

        if st.button("Actualizar previsión 72h", type="primary", width="stretch"):
            with st.spinner("Leyendo estación C8Z1 y 5 agencias meteorológicas..."):
                try:
                    ejecutar_prediccion(caudal_actual=q_manual, caudal_hace_6h=q_hace_6h)
                    st.success("Previsión actualizada.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Error: {exc}")

        if st.button("Auditar errores e informe", width="stretch"):
            with st.spinner("Evaluando aciertos/errores del día y actualizando informe..."):
                try:
                    ejecutar_auditoria(sincronizar_dfg=True)
                    st.success("Auditoría e informe actualizados.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Error: {exc}")

        if st.button("Reentrenar modelo con datos reales", width="stretch"):
            with st.spinner("Incorporando horas reales DFG (peso 3×) y reentrenando..."):
                try:
                    res_aud = ejecutar_auditoria(sincronizar_dfg=True, reentrenar=True)
                    info_r = res_aud.get("reentrenamiento", {})
                    if info_r.get("ok"):
                        st.success(f"Reentrenado con {info_r.get('n_horas_nuevas', 0)} h reales.")
                    else:
                        st.warning(info_r.get("mensaje", "Faltan horas reales nuevas."))
                    st.rerun()
                except Exception as exc:
                    st.error(f"Error: {exc}")

        st.markdown("---")
        st.markdown("**Opciones de visualización**")
        mostrar_5_escenarios = st.toggle("Ver los 5 modelos por separado", value=True)
        mostrar_banda = st.toggle("Mostrar banda de incertidumbre", value=True)
        mostrar_raw = st.toggle("Comparar sin autocalibrar", value=False)

        if estado_cal:
            st.markdown("---")
            st.markdown("**Estado de autocalibración**")
            st.caption(
                f"Factor global: **{estado_cal.get('factor_global', 1.0):.2f}×**  \n"
                f"Viento N/NW: **{estado_cal.get('factor_nnw', 1.0):.2f}×**  \n"
                f"Suelo saturado: **{estado_cal.get('factor_saturado', 1.0):.2f}×**  \n"
                f"Horas auditadas: **{estado_cal.get('n_pares_auditados', 0)} h**"
            )

    # =========================================================================
    # CARGA DE DATOS Y HERO DE DECISIÓN EN 2 SEGUNDOS
    # =========================================================================
    if not ULTIMA_PREDICCION_CSV.exists():
        st.info("Pulsa **«Actualizar previsión 72h»** en el panel izquierdo para generar la primera previsión.")
        return

    df_pred = pd.read_csv(ULTIMA_PREDICCION_CSV, parse_dates=["target_timestamp"])
    q0 = float(df_pred["caudal_q0_inicial"].iloc[0])
    idx_pico = int(df_pred["caudal_pred_calibrado"].idxmax())
    pico_val = float(df_pred.loc[idx_pico, "caudal_pred_calibrado"])
    pico_ts = df_pred.loc[idx_pico, "target_timestamp"]
    pico_h = int(df_pred.loc[idx_pico, "horizon_h"])

    horas_nav = df_pred[df_pred["caudal_pred_calibrado"] >= UMBRAL_KAYAK_M3S]
    es_nav = len(horas_nav) > 0
    prob_max = (
        float(df_pred["prob_navegable_10m3s_pct"].max())
        if "prob_navegable_10m3s_pct" in df_pred.columns
        else (100.0 if es_nav else 0.0)
    )
    lluvia_72h = float(df_pred["precip_leitza_mm"].sum())
    sat_7d = float(df_pred["saturacion_7d_mm"].iloc[0])
    nnw_pct = float((df_pred["viento_nnw_score"] >= 0.45).mean() * 100.0)
    run_ts = pd.to_datetime(df_pred["run_timestamp"].iloc[0]).strftime("%d/%m/%Y · %H:%M")

    if es_nav:
        ini_txt = formato_fecha_humana(horas_nav["target_timestamp"].iloc[0])
        fin_txt = formato_fecha_humana(horas_nav["target_timestamp"].iloc[-1])
        hero_cls, pill_cls = "hero-card hero-go", "hero-pill pill-go"
        pill_txt = f"NAVEGABLE · {len(horas_nav)} h"
        hero_title = f"Se espera ventana navegable en el Leitzaran ({pico_val:.1f} m³/s de pico)"
        hero_sub = (
            f"Tramo previsto por encima de 10 m³/s: <b>{ini_txt}</b> hasta <b>{fin_txt}</b> · "
            f"Probabilidad máxima: <b>{prob_max:.0f}%</b> · Actualizado {run_ts}"
        )
    elif prob_max >= 35.0:
        hero_cls, pill_cls = "hero-card hero-watch", "hero-pill pill-watch"
        pill_txt = f"VIGILAR · {prob_max:.0f}% prob."
        hero_title = f"Crecida justa cerca del límite (pico estimado {pico_val:.1f} m³/s)"
        hero_sub = (
            f"El consenso queda a <b>{max(0.0, 10.0 - pico_val):.1f} m³/s</b> del mínimo navegable, "
            f"con pico el <b>{formato_fecha_humana(pico_ts)}</b> · Actualizado {run_ts}"
        )
    else:
        hero_cls, pill_cls = "hero-card hero-no", "hero-pill pill-no"
        pill_txt = "NO NAVEGABLE (<10 m³/s)"
        hero_title = f"Caudal por debajo de 10 m³/s en las próximas 72 horas"
        hero_sub = (
            f"Pico máximo estimado de <b>{pico_val:.1f} m³/s</b> el <b>{formato_fecha_humana(pico_ts)}</b> · "
            f"Probabilidad máxima: <b>{prob_max:.0f}%</b> · Actualizado {run_ts}"
        )

    st.markdown(
        f"""
        <div class="{hero_cls}">
          <div>
            <div class="hero-eyebrow">Río Leitzaran · Estación C8Z1 (DFG) · Consenso 5 Agencias</div>
            <div class="hero-title">{hero_title}</div>
            <p class="hero-sub">{hero_sub}</p>
          </div>
          <div class="{pill_cls}">{pill_txt}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 5 Tarjetas KPI limpias
    acc_live = auditoria.get("acierto_10m3s_pct")
    acc_val_24 = metricas_train.get("metricas_rollout", {}).get("+24h", {}).get("acierto_10m3s_pct")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        tarjeta_kpi("Caudal Real Ahora", f"{q0:.2f} m³/s", "Estación C8Z1 en tiempo real")
    with c2:
        tarjeta_kpi(
            "Pico Previsto (72h)",
            f"{pico_val:.1f} m³/s",
            formato_fecha_humana(pico_ts),
            destacar=pico_val >= UMBRAL_KAYAK_M3S,
        )
    with c3:
        tarjeta_kpi(
            "Prob. >= 10 m³/s",
            f"{prob_max:.0f}%",
            f"{len(horas_nav)} h en zona navegable" if es_nav else "Máxima de las próximas 72h",
            destacar=prob_max >= 60.0,
        )
    with c4:
        tarjeta_kpi(
            "Lluvia 72h Leitza",
            f"{lluvia_72h:.1f} mm",
            f"Suelo 7d: {sat_7d:.0f} mm · N/NW {nnw_pct:.0f}%",
        )
    with c5:
        if acc_live is not None:
            tarjeta_kpi(
                "Precisión Real",
                f"{acc_live:.1f}%",
                f"Meta 95% · {auditoria.get('n_horas_caudal_auditadas', 0)} h auditadas",
                destacar=acc_live >= 95.0,
            )
        else:
            tarjeta_kpi(
                "Precisión (+24h)",
                f"{acc_val_24:.1f}%" if acc_val_24 is not None else "N/D",
                "Validación histórica 2018–2025",
            )

    # =========================================================================
    # PESTAÑAS LIMPIAS TIPO SEGMENTO
    # =========================================================================
    tab1, tab_laderas, tab_diario, tab_modelos, tab_hist = st.tabs(
        [
            "Previsión 72h",
            "Mapa de Cuenca y Laderas",
            "Éxitos y Mejoras (Meta 95%)",
            "Rendimiento de Modelos",
            "Guía del Río (2010–2025)",
        ]
    )

    # =========================================================================
    # TAB 1: PREVISIÓN 72H (LIMPIA, DIRECTA Y SIN SOLAPES)
    # =========================================================================
    with tab1:
        with st.container(border=True):
            st.markdown('<div class="section-head">Evolución del caudal en las próximas 72 horas</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-desc">Curva principal de consenso (5 proveedores meteorológicos) frente al mínimo navegable de 10 m³/s.</div>',
                unsafe_allow_html=True,
            )

            fig_q = go.Figure()
            y_top = max(14.5, float(df_pred["caudal_p90"].max()) * 1.24)
            pico_segunda_mitad = pico_h > (len(df_pred) / 2.0)

            fig_q.add_hrect(
                y0=UMBRAL_KAYAK_M3S,
                y1=y_top,
                fillcolor="rgba(10, 147, 150, 0.05)",
                line_width=0,
                annotation_text="Zona navegable (>= 10 m³/s)",
                annotation_position="top left" if pico_segunda_mitad else "top right",
                annotation=dict(
                    font=dict(color=COLOR_PRIMARY_DARK, size=11),
                    bgcolor="rgba(255,255,255,0.9)",
                    borderpad=4,
                ),
            )

            if mostrar_banda and "caudal_p10" in df_pred.columns:
                fig_q.add_trace(
                    go.Scatter(
                        x=list(df_pred["target_timestamp"]) + list(df_pred["target_timestamp"])[::-1],
                        y=list(df_pred["caudal_p90"]) + list(df_pred["caudal_p10"])[::-1],
                        fill="toself",
                        fillcolor="rgba(10, 147, 150, 0.11)",
                        line=dict(color="rgba(0,0,0,0)"),
                        hoverinfo="skip",
                        name="Rango probable (P10–P90)",
                    )
                )

            if mostrar_5_escenarios:
                for prov in PROVEEDORES_METEO:
                    pid = prov["id"]
                    col_q = f"caudal_prov_{pid}"
                    if col_q in df_pred.columns and df_pred[col_q].notna().any():
                        fig_q.add_trace(
                            go.Scatter(
                                x=df_pred["target_timestamp"],
                                y=df_pred[col_q],
                                mode="lines",
                                line=dict(
                                    color=COLORES_PROVEEDORES.get(pid, prov["color"]),
                                    width=1.3,
                                    dash="dot",
                                    shape="spline",
                                    smoothing=0.4,
                                ),
                                opacity=0.55,
                                name=NOMBRES_CORTOS.get(pid, prov["agencia"]),
                            )
                        )

            fig_q.add_trace(
                go.Scatter(
                    x=df_pred["target_timestamp"],
                    y=df_pred["caudal_pred_calibrado"],
                    mode="lines",
                    line=dict(color=COLOR_PRIMARY, width=3.5, shape="spline", smoothing=0.35),
                    name="Consenso 5 agencias",
                    hovertemplate="<b>%{x|%d/%m · %H:%M}</b><br>Caudal previsto: <b>%{y:.2f} m³/s</b><extra></extra>",
                )
            )

            if mostrar_raw:
                fig_q.add_trace(
                    go.Scatter(
                        x=df_pred["target_timestamp"],
                        y=df_pred["caudal_pred_raw"],
                        mode="lines",
                        line=dict(color="#94A3B8", width=1.6, dash="dash"),
                        name="Sin autocalibrar",
                    )
                )

            fig_q.add_trace(
                go.Scatter(
                    x=[pico_ts],
                    y=[pico_val],
                    mode="markers",
                    marker=dict(color=COLOR_PRIMARY_DARK, size=10, line=dict(color="#FFFFFF", width=2)),
                    showlegend=False,
                    hovertemplate="<b>Pico máximo</b><br>%{x|%d/%m · %H:%M}<br>%{y:.2f} m³/s<extra></extra>",
                )
            )

            fig_q.add_annotation(
                x=pico_ts,
                y=pico_val,
                text=f"<b>Pico {pico_val:.1f} m³/s</b> · {pico_ts.strftime('%d/%m %H:%M')}",
                showarrow=True,
                arrowhead=2,
                arrowwidth=1.4,
                arrowcolor=COLOR_PRIMARY_DARK,
                ax=0,
                ay=-36,
                font=dict(size=12, color="#0F172A"),
                bgcolor="#FFFFFF",
                bordercolor=COLOR_PRIMARY,
                borderwidth=1.2,
                borderpad=5,
            )

            fig_q.add_hline(
                y=UMBRAL_KAYAK_M3S,
                line_dash="dash",
                line_color=COLOR_DANGER,
                line_width=2.0,
                annotation_text="Mínimo kayak · 10 m³/s",
                annotation_position="bottom left" if pico_segunda_mitad else "bottom right",
                annotation=dict(
                    font=dict(color=COLOR_DANGER, size=11),
                    bgcolor="rgba(255,255,255,0.92)",
                    borderpad=3,
                ),
            )

            estilo_base_plotly(fig_q, height=440, bottom_margin=95)
            fig_q.update_layout(
                yaxis_title="Caudal (m³/s)",
                yaxis=dict(range=[0, y_top]),
                hovermode="x unified",
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=-0.18,
                    xanchor="center",
                    x=0.5,
                    bgcolor="rgba(248, 250, 252, 0.9)",
                    bordercolor="#E2E8F0",
                    borderwidth=1,
                ),
            )
            st.plotly_chart(fig_q, width="stretch")

        # Segunda fila: Probabilidad + Lluvia en 2 tarjetas limpias
        col_left, col_right = st.columns([1, 1.35], gap="medium")

        with col_left:
            with st.container(border=True):
                st.markdown('<div class="section-head">Probabilidad de superar 10 m³/s</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="section-desc">Combina el acuerdo entre las 5 agencias y la incertidumbre hidrológica.</div>',
                    unsafe_allow_html=True,
                )
                if "prob_navegable_10m3s_pct" in df_pred.columns:
                    fig_prob = go.Figure()
                    fig_prob.add_trace(
                        go.Scatter(
                            x=df_pred["target_timestamp"],
                            y=df_pred["prob_navegable_10m3s_pct"],
                            mode="lines",
                            fill="tozeroy",
                            fillcolor="rgba(10, 147, 150, 0.16)",
                            line=dict(color=COLOR_PRIMARY, width=2.5, shape="spline", smoothing=0.35),
                            hovertemplate="<b>%{x|%d/%m · %H:%M}</b><br>Probabilidad: <b>%{y:.0f}%</b><extra></extra>",
                        )
                    )
                    fig_prob.add_hline(
                        y=65,
                        line_dash="dot",
                        line_color=COLOR_SUCCESS,
                        annotation_text="Zona segura (65%)",
                        annotation_position="top left",
                        annotation=dict(bgcolor="rgba(255,255,255,0.9)", font=dict(size=10, color=COLOR_SUCCESS), borderpad=2),
                    )
                    estilo_base_plotly(fig_prob, height=300, bottom_margin=40)
                    fig_prob.update_layout(
                        yaxis_title="Probabilidad (%)",
                        yaxis=dict(range=[0, 108]),
                        showlegend=False,
                        hovermode="x unified",
                    )
                    st.plotly_chart(fig_prob, width="stretch")

        with col_right:
            with st.container(border=True):
                st.markdown('<div class="section-head">Lluvia prevista en Leitza (cabecera) y cota de nieve</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="section-desc">Consenso horario de lluvia (barras) y temperatura en cota alta 900 m (línea).</div>',
                    unsafe_allow_html=True,
                )
                fig_m = make_subplots(specs=[[{"secondary_y": True}]])
                fig_m.add_trace(
                    go.Bar(
                        x=df_pred["target_timestamp"],
                        y=df_pred["precip_leitza_mm"],
                        name="Lluvia consenso (mm/h)",
                        marker_color=COLOR_PRIMARY,
                        opacity=0.82,
                    ),
                    secondary_y=False,
                )
                fig_m.add_trace(
                    go.Scatter(
                        x=df_pred["target_timestamp"],
                        y=df_pred["temp_cota_alta_c"],
                        mode="lines",
                        line=dict(color="#6366F1", width=2.0, shape="spline", smoothing=0.4),
                        name="Temp. 900 m (°C)",
                    ),
                    secondary_y=True,
                )
                fig_m.add_hline(
                    y=1.5,
                    line_dash="dot",
                    line_color="#6366F1",
                    annotation_text="Nieve <1.5°C",
                    annotation_position="top left",
                    annotation=dict(bgcolor="rgba(255,255,255,0.9)", font=dict(size=10, color="#4F46E5"), borderpad=2),
                    secondary_y=True,
                )
                estilo_base_plotly(fig_m, height=300, bottom_margin=70)
                fig_m.update_layout(
                    hovermode="x unified",
                    legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
                )
                fig_m.update_yaxes(title_text="Lluvia (mm/h)", secondary_y=False)
                fig_m.update_yaxes(title_text="Temp. 900 m (°C)", showgrid=False, secondary_y=True)
                st.plotly_chart(fig_m, width="stretch")

        # Resumen limpio de las 5 agencias
        with st.container(border=True):
            st.markdown('<div class="section-head">Qué dice cada uno de los 5 proveedores meteorológicos (próximas 72h)</div>', unsafe_allow_html=True)
            filas_res = []
            for prov in PROVEEDORES_METEO:
                pid = prov["id"]
                col_p = f"precip_leitza_{pid}"
                col_q = f"caudal_prov_{pid}"
                if col_p in df_pred.columns and df_pred[col_p].notna().any():
                    filas_res.append(
                        {
                            "Proveedor": prov["nombre"],
                            "Lluvia 72h (mm)": round(float(df_pred[col_p].fillna(0.0).sum()), 1),
                            "Pico Previsto (m³/s)": round(float(df_pred[col_q].max()), 1) if col_q in df_pred.columns else np.nan,
                            "Horas >= 10 m³/s": int((df_pred[col_q] >= UMBRAL_KAYAK_M3S).sum()) if col_q in df_pred.columns else 0,
                        }
                    )
            if filas_res:
                st.dataframe(pd.DataFrame(filas_res), width="stretch", hide_index=True)

            with st.expander("Ver detalle hora a hora de los 5 proveedores"):
                cols_ver = [
                    "target_timestamp", "caudal_pred_calibrado", "prob_navegable_10m3s_pct",
                    "precip_leitza_mm", "precip_leitza_meteofrance_arome", "precip_leitza_dwd_icon_eu",
                    "precip_leitza_ecmwf_ifs", "precip_leitza_ukmo_unified", "precip_leitza_met_norway",
                    "temp_leitza_c", "wind_dir_deg",
                ]
                st.dataframe(df_pred[[c for c in cols_ver if c in df_pred.columns]], width="stretch", height=300)

    # =========================================================================
    # TAB LADERAS: MAPA DE CUENCA, DIVISORIA DE AGUAS Y SIMULADOR POR LADERA
    # =========================================================================
    with tab_laderas:
        df_laderas = obtener_lluvia_4_laderas(df_pred_ref=df_pred)
        df_aportes, resumen_laderas = calcular_aportes_por_ladera(df_pred, df_laderas)
        mapa_res_lad = {item["id"]: item for item in resumen_laderas}

        # 1) Mapa topográfico interactivo de la cuenca y las 4 laderas
        with st.container(border=True):
            c_map_head, c_map_opt = st.columns([2.2, 1])
            with c_map_head:
                st.markdown('<div class="section-head">Mapa interactivo de la cuenca del Leitzaran y sus 4 laderas</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="section-desc">Línea de divisoria de aguas (crestas que vierten al río), cauce principal, afluentes y lluvia prevista 72h en cada ladera.</div>',
                    unsafe_allow_html=True,
                )
            with c_map_opt:
                estilo_relieve = st.toggle("Ver relieve topográfico (curvas de nivel)", value=True)

            fig_map = go.Figure()

            # Polígonos sombreados de las 4 laderas
            for lad in LADERAS_LEITZARAN:
                lid = lad["id"]
                lats_p = [pt[0] for pt in lad["poligono"]]
                lons_p = [pt[1] for pt in lad["poligono"]]
                lluvia_l = mapa_res_lad.get(lid, {}).get("Lluvia 72h (mm)", 0.0)
                peso_crec = mapa_res_lad.get(lid, {}).get("Peso en la crecida (%)", int(lad["peso_area"] * 100))

                fig_map.add_trace(
                    go.Scattermap(
                        lat=lats_p,
                        lon=lons_p,
                        mode="lines",
                        fill="toself",
                        fillcolor=lad["fill_rgba"],
                        line=dict(color=lad["color"], width=1.8),
                        name=f"{lad['nombre_corto']} ({lluvia_l:.1f} mm)",
                        hovertemplate=(
                            f"<b>{lad['nombre']}</b><br>"
                            f"Superficie: {lad['area_km2']:.1f} km² ({int(lad['peso_area']*100)}%)<br>"
                            f"Llegada a C8Z1 (Tc): {lad['tc_rango']}<br>"
                            f"Lluvia prevista 72h: <b>{lluvia_l:.1f} mm</b><br>"
                            f"Aporte estimado a crecida: <b>{peso_crec:.0f}%</b><extra></extra>"
                        ),
                    )
                )

            # Línea exterior de divisoria de aguas (crestas que rodean toda la cuenca)
            fig_map.add_trace(
                go.Scattermap(
                    lat=[pt[0] for pt in DIVISORIA_CUENCA],
                    lon=[pt[1] for pt in DIVISORIA_CUENCA],
                    mode="lines",
                    line=dict(color="#0F172A", width=3.0),
                    name="Divisoria de aguas (crestas)",
                    hovertemplate="<b>Divisoria de aguas (límite de cuenca 124 km²)</b><extra></extra>",
                )
            )

            # Afluentes principales
            for idx_a, afl in enumerate(AFLUENTES):
                fig_map.add_trace(
                    go.Scattermap(
                        lat=[pt[0] for pt in afl["puntos"]],
                        lon=[pt[1] for pt in afl["puntos"]],
                        mode="lines",
                        line=dict(color="#38BDF8", width=2.4),
                        name="Afluentes" if idx_a == 0 else None,
                        showlegend=(idx_a == 0),
                        hovertemplate=f"<b>{afl['nombre']}</b><extra></extra>",
                    )
                )

            # Cauce principal del río Leitzaran
            fig_map.add_trace(
                go.Scattermap(
                    lat=[pt[0] for pt in CAUCE_PRINCIPAL],
                    lon=[pt[1] for pt in CAUCE_PRINCIPAL],
                    mode="lines",
                    line=dict(color="#0A9396", width=4.6),
                    name="Río Leitzaran (cauce)",
                    hovertemplate="<b>Río Leitzaran (cauce principal)</b><extra></extra>",
                )
            )

            # Pines informativos en cada ladera
            lats_c, lons_c, textos_c, hovers_c, colores_c = [], [], [], [], []
            for lad in LADERAS_LEITZARAN:
                lid = lad["id"]
                lluvia_l = mapa_res_lad.get(lid, {}).get("Lluvia 72h (mm)", 0.0)
                lats_c.append(lad["lat"])
                lons_c.append(lad["lon"])
                textos_c.append(f"{lad['nombre_corto']} · {lluvia_l:.0f} mm ({lad['tc_rango']})")
                hovers_c.append(
                    f"<b>{lad['nombre']}</b><br>Lluvia 72h: <b>{lluvia_l:.1f} mm</b><br>Tiempo llegada: {lad['tc_rango']}"
                )
                colores_c.append(lad["color"])

            fig_map.add_trace(
                go.Scattermap(
                    lat=lats_c,
                    lon=lons_c,
                    mode="markers+text",
                    marker=dict(size=12, color=colores_c),
                    text=textos_c,
                    textposition="top center",
                    textfont=dict(size=11, color="#0F172A"),
                    hovertext=hovers_c,
                    hoverinfo="text",
                    showlegend=False,
                )
            )

            # Pin destacado de la Estación C8Z1 (salida de cuenca)
            fig_map.add_trace(
                go.Scattermap(
                    lat=[ESTACION_C8Z1["lat"]],
                    lon=[ESTACION_C8Z1["lon"]],
                    mode="markers+text",
                    marker=dict(size=15, color=COLOR_DANGER),
                    text=[f"Estación C8Z1 ({q0:.1f} m³/s)"],
                    textposition="top right",
                    textfont=dict(size=12, color="#9F1239"),
                    name="Estación de aforo C8Z1",
                    hovertemplate=(
                        f"<b>{ESTACION_C8Z1['nombre']}</b><br>"
                        f"Caudal real actual: <b>{q0:.2f} m³/s</b><br>"
                        f"Altitud: {ESTACION_C8Z1['altitud_m']} m<extra></extra>"
                    ),
                )
            )

            map_cfg = dict(
                center=dict(lat=43.130, lon=-1.952),
                zoom=11.0,
                style="open-street-map" if estilo_relieve else "carto-positron",
            )
            if estilo_relieve:
                map_cfg["layers"] = [
                    {
                        "below": "traces",
                        "sourcetype": "raster",
                        "source": ["https://tile.opentopomap.org/{z}/{x}/{y}.png"],
                        "opacity": 0.78,
                    }
                ]

            fig_map.update_layout(
                map=map_cfg,
                height=520,
                margin=dict(l=0, r=0, t=6, b=82),
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=-0.03,
                    xanchor="center",
                    x=0.5,
                    bgcolor="rgba(255,255,255,0.95)",
                    bordercolor="#E2E8F0",
                    borderwidth=1,
                ),
            )
            st.plotly_chart(fig_map, width="stretch")

        # 2) Análisis en vivo: cómo aporta cada ladera al caudal de las próximas 72h
        col_ap, col_tab_lad = st.columns([1.25, 1], gap="medium")
        with col_ap:
            with st.container(border=True):
                st.markdown('<div class="section-head">¿Qué ladera genera la crecida de las próximas 72h?</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="section-desc">Contribución estimada de cada ladera según dónde cae la lluvia y cuánto tarda en llegar a C8Z1.</div>',
                    unsafe_allow_html=True,
                )
                if len(df_aportes) > 0:
                    fig_ap = go.Figure()
                    fig_ap.add_trace(
                        go.Scatter(
                            x=df_aportes["target_timestamp"],
                            y=df_aportes["caudal_base_m3s"],
                            mode="lines",
                            stackgroup="one",
                            name="Caudal base actual",
                            line=dict(width=0.5, color="#94A3B8"),
                            fillcolor="rgba(148, 163, 184, 0.35)",
                        )
                    )
                    for lad in LADERAS_LEITZARAN:
                        lid = lad["id"]
                        col_a = f"aporte_{lid}_m3s"
                        if col_a in df_aportes.columns:
                            fig_ap.add_trace(
                                go.Scatter(
                                    x=df_aportes["target_timestamp"],
                                    y=df_aportes[col_a],
                                    mode="lines",
                                    stackgroup="one",
                                    name=lad["nombre_corto"],
                                    line=dict(width=1.0, color=lad["color"]),
                                    fillcolor=lad["fill_rgba"].replace("0.24", "0.55").replace("0.22", "0.55"),
                                )
                            )
                    fig_ap.add_hline(y=UMBRAL_KAYAK_M3S, line_dash="dash", line_color=COLOR_DANGER, line_width=2.0)
                    estilo_base_plotly(fig_ap, height=340, bottom_margin=82)
                    fig_ap.update_layout(
                        yaxis_title="Caudal (m³/s)",
                        hovermode="x unified",
                        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
                    )
                    st.plotly_chart(fig_ap, width="stretch")

        with col_tab_lad:
            with st.container(border=True):
                st.markdown('<div class="section-head">Resumen hidrológico por ladera (72h)</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="section-desc">Cada zona tiene un peso físico y un tiempo de llegada distinto al aforo C8Z1.</div>',
                    unsafe_allow_html=True,
                )
                if resumen_laderas:
                    df_res_l = pd.DataFrame(resumen_laderas)[
                        ["Ladera / Subcuenca", "Superficie", "Llegada a C8Z1 (Tc)", "Lluvia 72h (mm)", "Peso en la crecida (%)"]
                    ]
                    st.dataframe(df_res_l, width="stretch", hide_index=True)

                for lad in LADERAS_LEITZARAN:
                    st.markdown(
                        f"<div style='font-size:0.82rem;color:#334155;margin-top:8px;padding-left:10px;border-left:3px solid {lad['color']};'>"
                        f"<b>{lad['nombre_corto']}</b> ({lad['tc_rango']}): {lad['papel_hidrologico']}</div>",
                        unsafe_allow_html=True,
                    )

        # 3) Simulador interactivo "What-If": ¿Qué pasa si llueve en una ladera u otra?
        with st.container(border=True):
            st.markdown('<div class="section-head">Simulador de lluvia por ladera: ¿cómo cambia el caudal según dónde llueva?</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-desc">Prueba distintos escenarios de lluvia (en 6 horas) sobre cada ladera para ver cuánto tarda el pico en llegar a C8Z1 y si supera los 10 m³/s.</div>',
                unsafe_allow_html=True,
            )

            # Escenarios rápidos en 1 clic
            if "sim_mm" not in st.session_state:
                st.session_state["sim_mm"] = {
                    "cabecera_sur": 25.0,
                    "ladera_este": 25.0,
                    "ladera_oeste": 15.0,
                    "tramo_bajo": 10.0,
                }

            p_b1, p_b2, p_b3, p_b4 = st.columns(4)
            if p_b1.button("Frente N/NW en Mandoegi (45 mm)", width="stretch"):
                st.session_state["sim_mm"] = {"cabecera_sur": 15.0, "ladera_este": 45.0, "ladera_oeste": 10.0, "tramo_bajo": 5.0}
            if p_b2.button("Tormenta en Leitza Sur (45 mm)", width="stretch"):
                st.session_state["sim_mm"] = {"cabecera_sur": 45.0, "ladera_este": 10.0, "ladera_oeste": 10.0, "tramo_bajo": 0.0}
            if p_b3.button("Chaparrón en Otieta Bajo (45 mm)", width="stretch"):
                st.session_state["sim_mm"] = {"cabecera_sur": 0.0, "ladera_este": 5.0, "ladera_oeste": 5.0, "tramo_bajo": 45.0}
            if p_b4.button("Temporal general (35 mm todo)", width="stretch"):
                st.session_state["sim_mm"] = {"cabecera_sur": 35.0, "ladera_este": 35.0, "ladera_oeste": 35.0, "tramo_bajo": 35.0}

            s_col1, s_col2 = st.columns([1, 1.55], gap="large")
            with s_col1:
                mm_sur = st.slider("Cabecera Sur · Leitza (mm en 6h)", 0.0, 80.0, float(st.session_state["sim_mm"]["cabecera_sur"]), 5.0)
                mm_este = st.slider("Ladera Este · Mandoegi (mm en 6h)", 0.0, 80.0, float(st.session_state["sim_mm"]["ladera_este"]), 5.0)
                mm_oeste = st.slider("Ladera Oeste · Berastegi (mm en 6h)", 0.0, 80.0, float(st.session_state["sim_mm"]["ladera_oeste"]), 5.0)
                mm_bajo = st.slider("Tramo Bajo · Otieta (mm en 6h)", 0.0, 80.0, float(st.session_state["sim_mm"]["tramo_bajo"]), 5.0)

                estado_suelo_sim = st.selectbox(
                    "Estado previo del suelo",
                    [
                        "Seco (tras 10+ días sin lluvia)",
                        "Húmedo (otoño/invierno normal)",
                        "Muy saturado (tras varias lluvias)",
                    ],
                    index=1,
                )
                c_sim_a, c_sim_b = st.columns(2)
                q0_sim = c_sim_a.number_input("Caudal inicial (m³/s)", 0.5, 30.0, 4.0, 0.5)
                viento_nnw_sim = c_sim_b.toggle("Viento N/NW", value=True)

            df_sim = simular_escenario_laderas(
                lluvias_6h_mm={
                    "cabecera_sur": mm_sur,
                    "ladera_este": mm_este,
                    "ladera_oeste": mm_oeste,
                    "tramo_bajo": mm_bajo,
                },
                q0_inicial=q0_sim,
                estado_suelo=estado_suelo_sim,
                viento_nnw=viento_nnw_sim,
            )

            with s_col2:
                idx_p_sim = int(df_sim["caudal_total_m3s"].idxmax())
                pico_sim = float(df_sim.loc[idx_p_sim, "caudal_total_m3s"])
                hora_p_sim = int(df_sim.loc[idx_p_sim, "hora"])
                h_nav_sim = int(df_sim["supera_10m3s"].sum())

                k_s1, k_s2, k_s3 = st.columns(3)
                with k_s1:
                    tarjeta_kpi("Pico Simulado", f"{pico_sim:.1f} m³/s", "En estación C8Z1", destacar=pico_sim >= 10.0)
                with k_s2:
                    tarjeta_kpi("Llegada del Pico", f"+{hora_p_sim} horas", "Desde inicio de la lluvia")
                with k_s3:
                    tarjeta_kpi("Horas >= 10 m³/s", f"{h_nav_sim} h", "Ventana navegable estimada", destacar=h_nav_sim > 0)

                st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
                fig_sim = go.Figure()
                fig_sim.add_trace(
                    go.Scatter(
                        x=df_sim["hora"], y=df_sim["caudal_base_m3s"],
                        mode="lines", stackgroup="sim", name="Caudal base",
                        line=dict(width=0.5, color="#94A3B8"), fillcolor="rgba(148, 163, 184, 0.30)",
                    )
                )
                for lad in LADERAS_LEITZARAN:
                    lid = lad["id"]
                    fig_sim.add_trace(
                        go.Scatter(
                            x=df_sim["hora"], y=df_sim[f"aporte_{lid}_m3s"],
                            mode="lines", stackgroup="sim", name=lad["nombre_corto"],
                            line=dict(width=1.0, color=lad["color"]),
                            fillcolor=lad["fill_rgba"].replace("0.24", "0.55").replace("0.22", "0.55"),
                        )
                    )
                fig_sim.add_hline(
                    y=UMBRAL_KAYAK_M3S,
                    line_dash="dash",
                    line_color=COLOR_DANGER,
                    line_width=2.0,
                    annotation_text="10 m³/s (mínimo kayak)",
                    annotation_position="top right",
                    annotation=dict(bgcolor="rgba(255,255,255,0.9)", font=dict(color=COLOR_DANGER, size=11), borderpad=2),
                )
                estilo_base_plotly(fig_sim, height=310, bottom_margin=82)
                fig_sim.update_layout(
                    xaxis_title="Horas desde el inicio de la lluvia",
                    yaxis_title="Caudal en C8Z1 (m³/s)",
                    hovermode="x unified",
                    legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
                )
                st.plotly_chart(fig_sim, width="stretch")

    # =========================================================================
    # TAB 2: ÉXITOS, FRACASOS E INFORME HACIA EL 95%
    # =========================================================================
    with tab_diario:
        acc_acum = auditoria.get("acierto_10m3s_pct")
        res_dias = auditoria.get("resumen_dias", {"exitos": 0, "aceptables": 0, "fracasos": 0})
        n_obs_total = len(pd.read_csv(OBS_REALES_CSV)) if OBS_REALES_CSV.exists() else 0

        with st.container(border=True):
            st.markdown('<div class="section-head">Camino hacia el 95% de precisión operativa</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-desc">Cada día comparamos lo que predijo la app contra lo que realmente midió la estación C8Z1.</div>',
                unsafe_allow_html=True,
            )

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                tarjeta_kpi(
                    "Acierto Actual",
                    f"{acc_acum:.1f}%" if acc_acum is not None else "N/D",
                    f"Faltan {max(0.0, OBJETIVO_ACIERTO_PCT - acc_acum):.1f} puntos para el 95%" if acc_acum is not None else "Pendiente",
                    destacar=True,
                )
            with m2:
                tarjeta_kpi("Días Éxito / Aceptable", f"{res_dias.get('exitos', 0)} / {res_dias.get('aceptables', 0)}", "Jornadas bien resueltas")
            with m3:
                tarjeta_kpi("Días a Pulir", f"{res_dias.get('fracasos', 0)}", "Analizados abajo con causa raíz")
            with m4:
                tarjeta_kpi("Horas Reales DFG", f"{n_obs_total} h", "Guardadas para reentrenar (peso 3×)")

            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            if acc_acum is not None:
                st.progress(
                    float(np.clip(acc_acum / OBJETIVO_ACIERTO_PCT, 0.0, 1.0)),
                    text=f"Progreso hacia la meta del 95%: {acc_acum:.1f}% / 95.0%",
                )

        # Diario Día a Día
        with st.container(border=True):
            st.markdown('<div class="section-head">Diario de éxitos y fracasos (día a día)</div>', unsafe_allow_html=True)
            df_diario = pd.read_csv(DIARIO_AUDITORIA_CSV) if DIARIO_AUDITORIA_CSV.exists() else pd.DataFrame()
            if len(df_diario) > 0:
                df_d_ord = df_diario.sort_values("fecha")
                col_map = {"ÉXITO": COLOR_PRIMARY, "ACEPTABLE": "#0284C7", "FRACASO": COLOR_DANGER}
                fig_ev = go.Figure()
                fig_ev.add_trace(
                    go.Bar(
                        x=df_d_ord["fecha"],
                        y=df_d_ord["acierto_10m3s_pct"],
                        marker_color=[col_map.get(v, "#64748B") for v in df_d_ord["veredicto"]],
                        text=[f"{v:.0f}%" for v in df_d_ord["acierto_10m3s_pct"]],
                        textposition="outside",
                        width=0.45,
                    )
                )
                fig_ev.add_hline(
                    y=OBJETIVO_ACIERTO_PCT,
                    line_dash="dash",
                    line_color=COLOR_SUCCESS,
                    line_width=2.0,
                    annotation_text="Meta 95%",
                    annotation_position="top left",
                    annotation=dict(bgcolor="rgba(255,255,255,0.92)", font=dict(color=COLOR_SUCCESS, size=11), borderpad=3),
                )
                estilo_base_plotly(fig_ev, height=250, bottom_margin=36)
                fig_ev.update_layout(yaxis_title="% Acierto (>10 m³/s)", yaxis=dict(range=[0, 114]), showlegend=False)
                st.plotly_chart(fig_ev, width="stretch")

                cols_d = [
                    "fecha", "veredicto", "acierto_10m3s_pct", "clasificacion_kayak",
                    "pico_real_m3s", "pico_pred_m3s", "error_pico_m3s", "causa_raiz",
                ]
                st.dataframe(df_diario[[c for c in cols_d if c in df_diario.columns]], width="stretch", hide_index=True)
            else:
                st.info("Pulsa **«Auditar errores e informe»** en la barra izquierda para evaluar los días acumulados.")

        # Propuestas de mejora + descarga de informe
        col_prop, col_inf = st.columns([1.45, 1], gap="medium")
        with col_prop:
            with st.container(border=True):
                st.markdown('<div class="section-head">Plan de mejoras detectadas automáticamente</div>', unsafe_allow_html=True)
                propuestas = auditoria.get("propuestas_mejora", [])
                if propuestas:
                    for idx_p, prop in enumerate(propuestas, start=1):
                        prio = prop.get("prioridad", "MEDIA")
                        tag_cls = "tag-high" if prio == "ALTA" else ("tag-ok" if "CUMPLIDO" in prio else "tag-med")
                        st.markdown(
                            f"""
                            <div class="action-card">
                              <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                                <span style="font-weight:700; color:#0F172A;">{idx_p}. {prop.get('area', '')}</span>
                                <span class="{tag_cls}">{prio}</span>
                              </div>
                              <div style="font-size:0.88rem; color:#334155; margin-bottom:5px;">{prop.get('problema', '')}</div>
                              <div style="font-size:0.86rem; color:#0F766E;"><b>Acción:</b> {prop.get('accion_propuesta', '')}</div>
                              <div style="font-size:0.78rem; color:#64748B; margin-top:5px;">Impacto estimado: {prop.get('impacto_esperado', '')}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                else:
                    st.info("Ejecuta una auditoría para ver recomendaciones personalizadas.")

        with col_inf:
            with st.container(border=True):
                st.markdown('<div class="section-head">Informe de auditoría exportable</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="section-desc">Descarga el informe completo en Markdown para revisar la evolución y decidir ajustes.</div>',
                    unsafe_allow_html=True,
                )
                if INFORME_MEJORA_MD.exists():
                    md_informe = INFORME_MEJORA_MD.read_text(encoding="utf-8")
                    st.download_button(
                        label="Descargar informe completo (.md)",
                        data=md_informe,
                        file_name=f"informe_leitzaran_c8z1_{pd.Timestamp.now().strftime('%Y%m%d')}.md",
                        mime="text/markdown",
                        type="primary",
                        width="stretch",
                    )
                    with st.expander("Vista previa del informe", expanded=False):
                        st.markdown(md_informe)
                else:
                    st.info("Aún no se ha generado ningún informe.")

    # =========================================================================
    # TAB 3: RENDIMIENTO DE LOS MODELOS (METEO VS HIDRO + 5 PROVEEDORES)
    # =========================================================================
    with tab_modelos:
        desc = auditoria.get("descomposicion_error", {})
        mc = auditoria.get("matriz_confusion_10m3s", {})

        c_izq, c_der = st.columns([1, 1.35], gap="medium")
        with c_izq:
            with st.container(border=True):
                st.markdown('<div class="section-head">¿De dónde viene el error?</div>', unsafe_allow_html=True)
                if desc.get("disponible"):
                    fig_pie = go.Figure(
                        data=[
                            go.Pie(
                                labels=["Previsión de lluvia (Meteo)", "Modelo de cuenca (Hidrología)"],
                                values=[desc.get("pct_error_meteo", 50), desc.get("pct_error_hidrologico", 50)],
                                hole=0.58,
                                marker=dict(colors=[COLOR_PRIMARY, "#94A3B8"]),
                                textinfo="label+percent",
                                textfont=dict(size=12),
                            )
                        ]
                    )
                    estilo_base_plotly(fig_pie, height=270, bottom_margin=20)
                    fig_pie.update_layout(showlegend=False)
                    st.plotly_chart(fig_pie, width="stretch")
                    st.caption(desc.get("diagnostico", ""))
                else:
                    st.info("Se necesitan algunos días auditados para separar el origen del error.")

                if auditoria.get("n_horas_caudal_auditadas", 0) > 0:
                    st.markdown("**Resumen decisiones kayak (10 m³/s):**")
                    st.caption(
                        f"Aciertos navegable: **{mc.get('TP', 0)} h** · "
                        f"Aciertos bajo: **{mc.get('TN', 0)} h** · "
                        f"Falsas alarmas: **{mc.get('FP_falsa_alarma', 0)} h** · "
                        f"Bajadas perdidas: **{mc.get('FN_bajada_perdida', 0)} h**"
                    )

        with c_der:
            with st.container(border=True):
                st.markdown('<div class="section-head">Peso actual de los 5 proveedores (aprendido automáticamente)</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="section-desc">Base de calibración: {pesos_prov.get("origen", "pesos iniciales")}</div>',
                    unsafe_allow_html=True,
                )
                metricas_p = pesos_prov.get("metricas_por_proveedor", {})
                filas_w = []
                for p in PROVEEDORES_METEO:
                    pid = p["id"]
                    mp = metricas_p.get(pid, {})
                    filas_w.append(
                        {
                            "Agencia": NOMBRES_CORTOS.get(pid, p["agencia"]),
                            "Peso Global (%)": round(float(mp.get("peso_global", p["peso_inicial"])) * 100.0, 1),
                            "Peso N/NW (%)": round(float(mp.get("peso_nnw", p["peso_inicial"])) * 100.0, 1),
                            "Error Lluvia (mm/h)": mp.get("mae_mm_h") if mp.get("mae_mm_h") is not None else "—",
                            "Sesgo": f"{mp['sesgo_ratio']:.2f}×" if mp.get("sesgo_ratio") is not None else "—",
                        }
                    )
                df_w = pd.DataFrame(filas_w).sort_values("Peso Global (%)", ascending=False)
                st.dataframe(df_w, width="stretch", hide_index=True)

        # Predicho vs Real en vivo
        if LOG_PREDICCIONES_CSV.exists() and OBS_REALES_CSV.exists():
            log_df = pd.read_csv(LOG_PREDICCIONES_CSV, parse_dates=["target_timestamp"])
            obs_df = pd.read_csv(OBS_REALES_CSV, parse_dates=["timestamp"])
            obs_df["timestamp"] = obs_df["timestamp"].dt.floor("h")
            cruce = pd.merge(
                log_df[log_df["horizon_h"] >= 1],
                obs_df[["timestamp", "caudal_real_m3s"]].drop_duplicates("timestamp", keep="last"),
                left_on="target_timestamp",
                right_on="timestamp",
                how="inner",
            )
            if len(cruce) > 0:
                with st.container(border=True):
                    st.markdown('<div class="section-head">Comparativa real: Predicho vs. Medido en C8Z1</div>', unsafe_allow_html=True)
                    fig_aud = go.Figure()
                    fig_aud.add_trace(
                        go.Scatter(
                            x=cruce["target_timestamp"],
                            y=cruce["caudal_real_m3s"],
                            mode="lines+markers",
                            name="Caudal real (DFG C8Z1)",
                            line=dict(color="#0F172A", width=2.6),
                            marker=dict(size=5),
                        )
                    )
                    fig_aud.add_trace(
                        go.Scatter(
                            x=cruce["target_timestamp"],
                            y=cruce["caudal_pred_calibrado"],
                            mode="lines+markers",
                            name="Predicción autocalibrada",
                            line=dict(color=COLOR_PRIMARY, width=2.2),
                            marker=dict(size=5),
                        )
                    )
                    fig_aud.add_hline(y=UMBRAL_KAYAK_M3S, line_dash="dash", line_color=COLOR_DANGER, line_width=1.8)
                    estilo_base_plotly(fig_aud, height=330, bottom_margin=72)
                    fig_aud.update_layout(
                        yaxis_title="Caudal (m³/s)",
                        hovermode="x unified",
                        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
                    )
                    st.plotly_chart(fig_aud, width="stretch")

        with st.expander("Detalle técnico: validación histórica de LightGBM e importancia de variables"):
            if metricas_train:
                rollout = metricas_train.get("metricas_rollout", {})
                filas_m = []
                for h_key in ("+6h", "+24h", "+48h", "+72h", "global_1_72h"):
                    if h_key in rollout:
                        m = rollout[h_key]
                        filas_m.append(
                            {
                                "Horizonte": h_key,
                                "MAE (m³/s)": m["mae_m3s"],
                                "RMSE (m³/s)": m["rmse_m3s"],
                                "NSE": m["nse"],
                                "Acierto >10 m³/s (%)": m["acierto_10m3s_pct"],
                                "F1 >10 (%)": m["f1_10m3s_pct"],
                            }
                        )
                if filas_m:
                    st.dataframe(pd.DataFrame(filas_m), width="stretch", hide_index=True)

                imp = metricas_train.get("top_feature_importances_pct", {})
                if imp:
                    df_imp = pd.DataFrame(
                        {"Variable": list(imp.keys())[:10], "Importancia (%)": list(imp.values())[:10]}
                    ).sort_values("Importancia (%)", ascending=True)
                    fig_imp = px.bar(
                        df_imp, x="Importancia (%)", y="Variable", orientation="h",
                        color_discrete_sequence=[COLOR_PRIMARY],
                    )
                    estilo_base_plotly(fig_imp, height=320, bottom_margin=36)
                    st.plotly_chart(fig_imp, width="stretch")

    # =========================================================================
    # TAB 4: GUÍA DEL RÍO LEITZARAN Y CLIMATOLOGÍA REAL (2010–2025)
    # =========================================================================
    with tab_hist:
        # 1) Ficha de carácter de la cuenca (lenguaje claro y práctico)
        with st.container(border=True):
            st.markdown('<div class="section-head">¿Qué tipo de cuenca es el río Leitzaran?</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-desc">Claves hidrológicas que explican por qué este río sube y baja tan rápido y cuándo merece la pena preparar el kayak.</div>',
                unsafe_allow_html=True,
            )
            g1, g2, g3, g4 = st.columns(4)
            with g1:
                st.markdown(
                    """
                    <div class="action-card" style="height:100%;">
                      <div style="font-size:0.74rem;font-weight:700;color:#0A9396;text-transform:uppercase;margin-bottom:4px;">Cuenca atlántica torrencial</div>
                      <div style="font-weight:700;font-size:1.05rem;margin-bottom:6px;">124 km² encajonados</div>
                      <div style="font-size:0.84rem;color:#475569;line-height:1.45;">
                        Valle estrecho y con fuerte pendiente desde Leitza (Navarra) hasta Andoain (Gipuzkoa). Régimen <b>pluvial-oceánico</b> sin embalses reguladores que frenen las crecidas.
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with g2:
                st.markdown(
                    """
                    <div class="action-card" style="height:100%;">
                      <div style="font-size:0.74rem;font-weight:700;color:#0A9396;text-transform:uppercase;margin-bottom:4px;">Reacción muy rápida</div>
                      <div style="font-weight:700;font-size:1.05rem;margin-bottom:6px;">Solo 3 a 6 horas</div>
                      <div style="font-size:0.84rem;color:#475569;line-height:1.45;">
                        Desde que llueve fuerte en cabecera (Leitza) hasta que el pico llega a C8Z1 pasan <b>3–6 horas</b>. Por eso es clave mirar previsiones horarias y no medias diarias.
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with g3:
                st.markdown(
                    """
                    <div class="action-card" style="height:100%;">
                      <div style="font-size:0.74rem;font-weight:700;color:#0A9396;text-transform:uppercase;margin-bottom:4px;">Suelo y vientos N/NW</div>
                      <div style="font-weight:700;font-size:1.05rem;margin-bottom:6px;">Efecto esponja + orografía</div>
                      <div style="font-size:0.84rem;color:#475569;line-height:1.45;">
                        Tras días secos el terreno absorbe los primeros <b>20–30 mm</b>. Con el suelo saturado (nov–mar) y frentes de <b>Norte / Noroeste</b>, la lluvia real en cabecera se dispara.
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with g4:
                st.markdown(
                    """
                    <div class="action-card" style="height:100%;">
                      <div style="font-size:0.74rem;font-weight:700;color:#0A9396;text-transform:uppercase;margin-bottom:4px;">Efecto nieve en cabecera</div>
                      <div style="font-weight:700;font-size:1.05rem;margin-bottom:6px;">Cota 800–1.000 m</div>
                      <div style="font-size:0.84rem;color:#475569;line-height:1.45;">
                        Si en Leitza (475 m) baja de <b>1,5–2 °C</b>, parte de la lluvia queda retenida como nieve en las cumbres y no suma caudal inmediato, aunque puede provocar crecidas con el deshielo.
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        if CAUDAL_DIARIO_REAL_CSV.exists():
            df_hist = parsear_matriz_diaria_dfg(CAUDAL_DIARIO_REAL_CSV)
            df_hist["mes"] = df_hist["fecha"].dt.month
            df_hist["anio_hidro"] = np.where(
                df_hist["mes"] >= 10,
                df_hist["fecha"].dt.year.astype(str) + "-" + (df_hist["fecha"].dt.year + 1).astype(str).str[-2:],
                (df_hist["fecha"].dt.year - 1).astype(str) + "-" + df_hist["fecha"].dt.year.astype(str).str[-2:],
            )
            df_hist["nav"] = df_hist["caudal_diario_m3s"] >= UMBRAL_KAYAK_M3S
            df_hist["optimo"] = (df_hist["caudal_diario_m3s"] >= 10.0) & (df_hist["caudal_diario_m3s"] < 20.0)
            df_hist["alto"] = (df_hist["caudal_diario_m3s"] >= 20.0) & (df_hist["caudal_diario_m3s"] < 40.0)
            df_hist["extremo"] = df_hist["caudal_diario_m3s"] >= 40.0

            # Estadísticas reales por temporada hidrológica (Oct -> Sep)
            por_temp = df_hist.groupby("anio_hidro", as_index=False).agg(
                dias_nav=("nav", "sum"),
                dias_optimo=("optimo", "sum"),
                dias_alto=("alto", "sum"),
                dias_extremo=("extremo", "sum"),
                max_m3s=("caudal_diario_m3s", "max"),
            )
            media_dias_anio = float(por_temp["dias_nav"].mean())
            fila_max_temp = por_temp.loc[por_temp["dias_nav"].idxmax()]
            fila_min_temp = por_temp.loc[por_temp["dias_nav"].idxmin()]

            # Detectar ventanas/olas independientes de crecida (>= 10 m³/s) y su duración real
            nav_arr = df_hist["nav"].to_numpy(dtype=bool)
            rachas = []
            actual = 0
            for v in nav_arr:
                if v:
                    actual += 1
                elif actual > 0:
                    rachas.append(actual)
                    actual = 0
            if actual > 0:
                rachas.append(actual)
            olas_por_anio = len(rachas) / max(len(por_temp), 1)
            duracion_mediana_d = float(np.median(rachas)) if rachas else 0.0
            duracion_media_d = float(np.mean(rachas)) if rachas else 0.0
            racha_max_d = int(max(rachas)) if rachas else 0

            # Velocidad empírica real de bajada del río (recesión en 24h sin lluvia nueva)
            q_s = df_hist["caudal_diario_m3s"].to_numpy(dtype=float)
            ratios_bajada = [
                q_s[i + 1] / q_s[i]
                for i in range(len(q_s) - 1)
                if q_s[i] >= 10.0 and q_s[i + 1] < q_s[i] * 0.92
            ]
            retencion_24h = float(np.median(ratios_bajada)) if ratios_bajada else 0.62
            caida_24h_pct = (1.0 - retencion_24h) * 100.0

            # 2) KPIs de "¿Cuántos días al año hay agua para remar?"
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            h1, h2, h3, h4, h5 = st.columns(5)
            with h1:
                tarjeta_kpi(
                    "Media Días / Año",
                    f"{media_dias_anio:.0f} días",
                    f"{df_hist['nav'].mean() * 100:.1f}% del año (>= 10 m³/s)",
                    destacar=True,
                )
            with h2:
                tarjeta_kpi(
                    "Rango entre Años",
                    f"{int(fila_min_temp['dias_nav'])} – {int(fila_max_temp['dias_nav'])} d",
                    f"Mín {fila_min_temp['anio_hidro']} · Máx {fila_max_temp['anio_hidro']}",
                )
            with h3:
                tarjeta_kpi(
                    "Olas de Crecida / Año",
                    f"~{olas_por_anio:.1f} olas",
                    "Episodios independientes >= 10 m³/s",
                )
            with h4:
                tarjeta_kpi(
                    "Duración por Crecida",
                    f"{duracion_mediana_d:.0f} – {duracion_media_d:.1f} días",
                    f"Racha récord: {racha_max_d} días seguidos",
                )
            with h5:
                tarjeta_kpi(
                    "Ritmo de Bajada (24h)",
                    f"-{caida_24h_pct:.0f}% / día",
                    "Caída típica al dejar de llover",
                )

            st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

            # 3) Días navegables por temporada hidrológica (desglosado por bandas de kayak)
            with st.container(border=True):
                st.markdown('<div class="section-head">¿Cuántos días al año ha habido agua para remar? (Temporadas 2010–2025)</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="section-desc">Desglose real por nivel de intensidad para kayak: <b>Óptimo (10–20 m³/s)</b>, <b>Alto / Potente (20–40 m³/s)</b> y <b>Extremo (>40 m³/s)</b>.</div>',
                    unsafe_allow_html=True,
                )
                fig_anios = go.Figure()
                fig_anios.add_trace(
                    go.Bar(
                        x=por_temp["anio_hidro"],
                        y=por_temp["dias_optimo"],
                        name="Óptimo (10–20 m³/s)",
                        marker_color=COLOR_PRIMARY,
                    )
                )
                fig_anios.add_trace(
                    go.Bar(
                        x=por_temp["anio_hidro"],
                        y=por_temp["dias_alto"],
                        name="Alto / Potente (20–40 m³/s)",
                        marker_color="#0284C7",
                    )
                )
                fig_anios.add_trace(
                    go.Bar(
                        x=por_temp["anio_hidro"],
                        y=por_temp["dias_extremo"],
                        name="Extremo (> 40 m³/s)",
                        marker_color="#0F172A",
                    )
                )
                fig_anios.add_hline(
                    y=media_dias_anio,
                    line_dash="dash",
                    line_color=COLOR_DANGER,
                    line_width=1.8,
                    annotation_text=f"Media: {media_dias_anio:.1f} días/año",
                    annotation_position="top left",
                    annotation=dict(bgcolor="rgba(255,255,255,0.92)", font=dict(color=COLOR_DANGER, size=11), borderpad=3),
                )
                estilo_base_plotly(fig_anios, height=340, bottom_margin=82)
                fig_anios.update_layout(
                    barmode="stack",
                    yaxis_title="Días navegables (>= 10 m³/s)",
                    hovermode="x unified",
                    legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
                )
                st.plotly_chart(fig_anios, width="stretch")

                # Resumen de bandas por año
                b1, b2, b3, b4 = st.columns(4)
                b1.caption(f"🟢 **Óptimo (10–20 m³/s):** ~**{por_temp['dias_optimo'].mean():.1f} días/año** (el punto dulce clásico)")
                b2.caption(f"🔵 **Alto (20–40 m³/s):** ~**{por_temp['dias_alto'].mean():.1f} días/año** (río rápido y potente)")
                b3.caption(f"⚫ **Extremo (>40 m³/s):** ~**{por_temp['dias_extremo'].mean():.1f} días/año** (crecidas fuertes / precaución)")
                b4.caption(f"⚪ **Seco (<10 m³/s):** ~**{365.25 - media_dias_anio:.0f} días/año** (sin caudal navegable)")

            # 4) Calendario mensual: ¿En qué meses suele haber agua? (Estacionalidad + Heatmap 15 años)
            col_mes, col_heat = st.columns([1, 1.15], gap="medium")
            orden_meses_hidro = [10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8, 9]
            meses_n = {1: "Ene", 2: "Feb", 3: "Mar", 4: "Abr", 5: "May", 6: "Jun", 7: "Jul", 8: "Ago", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dic"}

            with col_mes:
                with st.container(border=True):
                    st.markdown('<div class="section-head">¿En qué meses suele haber agua?</div>', unsafe_allow_html=True)
                    st.markdown(
                        '<div class="section-desc">Media de días navegables por mes (ordenados por año hidrológico Oct → Sep).</div>',
                        unsafe_allow_html=True,
                    )
                    por_mes = (
                        df_hist.groupby("mes", as_index=False)
                        .agg(
                            dias_mes=("nav", lambda s: s.sum() / max(len(por_temp), 1)),
                            prob_nav_pct=("nav", lambda s: s.mean() * 100.0),
                            media_m3s=("caudal_diario_m3s", "mean"),
                        )
                    )
                    por_mes["orden"] = por_mes["mes"].map({m: i for i, m in enumerate(orden_meses_hidro)})
                    por_mes = por_mes.sort_values("orden")
                    por_mes["Mes"] = por_mes["mes"].map(meses_n)

                    fig_mes = make_subplots(specs=[[{"secondary_y": True}]])
                    fig_mes.add_trace(
                        go.Bar(
                            x=por_mes["Mes"],
                            y=por_mes["dias_mes"],
                            name="Días/mes >= 10 m³/s",
                            marker_color=COLOR_PRIMARY,
                            opacity=0.88,
                            text=[f"{v:.1f}" for v in por_mes["dias_mes"]],
                            textposition="outside",
                        ),
                        secondary_y=False,
                    )
                    fig_mes.add_trace(
                        go.Scatter(
                            x=por_mes["Mes"],
                            y=por_mes["media_m3s"],
                            mode="lines+markers",
                            name="Caudal medio (m³/s)",
                            line=dict(color="#0F172A", width=2.2),
                        ),
                        secondary_y=True,
                    )
                    estilo_base_plotly(fig_mes, height=360, bottom_margin=76)
                    fig_mes.update_layout(
                        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
                    )
                    fig_mes.update_yaxes(title_text="Días navegables / mes", range=[0, float(por_mes["dias_mes"].max()) * 1.22], secondary_y=False)
                    fig_mes.update_yaxes(title_text="Caudal medio (m³/s)", showgrid=False, secondary_y=True)
                    st.plotly_chart(fig_mes, width="stretch")

            with col_heat:
                with st.container(border=True):
                    st.markdown('<div class="section-head">Calendario histórico de días navegables (15 temporadas)</div>', unsafe_allow_html=True)
                    st.markdown(
                        '<div class="section-desc">Número real de días con >= 10 m³/s en cada mes desde 2010 hasta 2025.</div>',
                        unsafe_allow_html=True,
                    )
                    piv = (
                        df_hist.pivot_table(index="anio_hidro", columns="mes", values="nav", aggfunc="sum", fill_value=0)
                        .reindex(columns=orden_meses_hidro, fill_value=0)
                    )
                    piv.columns = [meses_n[m] for m in orden_meses_hidro]

                    fig_heat = go.Figure(
                        data=go.Heatmap(
                            z=piv.to_numpy(),
                            x=list(piv.columns),
                            y=list(piv.index),
                            colorscale=[[0.0, "#F8FAFC"], [0.25, "#CCFBF1"], [0.6, "#14B8A6"], [1.0, "#0F766E"]],
                            text=piv.to_numpy(),
                            texttemplate="%{text}",
                            textfont=dict(size=10),
                            hovertemplate="Temporada <b>%{y}</b> · <b>%{x}</b><br>Días navegables: <b>%{z}</b><extra></extra>",
                            colorbar=dict(title="Días", thickness=12),
                        )
                    )
                    estilo_base_plotly(fig_heat, height=360, bottom_margin=40)
                    fig_heat.update_yaxes(autorange="reversed", showgrid=False)
                    st.plotly_chart(fig_heat, width="stretch")

            # 5) Guía práctica de recesión ("¿Cuánto dura el agua?") + Top 10 crecidas históricas
            col_rec, col_top = st.columns([1, 1.15], gap="medium")
            with col_rec:
                with st.container(border=True):
                    st.markdown('<div class="section-head">Regla práctica de bajada (sin lluvia nueva)</div>', unsafe_allow_html=True)
                    st.markdown(
                        f'<div class="section-desc">Calculada sobre todas las bajadas reales de C8Z1: el río pierde de media un <b>{caida_24h_pct:.0f}%</b> cada 24h cuando deja de llover.</div>',
                        unsafe_allow_html=True,
                    )
                    tabla_rec = []
                    for q_ini in (35.0, 25.0, 18.0, 14.0, 11.0):
                        q_d1 = q_ini * retencion_24h
                        q_d2 = q_d1 * retencion_24h
                        dias_disp = max(0.0, float(np.log(UMBRAL_KAYAK_M3S / q_ini) / np.log(retencion_24h)))
                        tabla_rec.append(
                            {
                                "Si hoy marca": f"{q_ini:.0f} m³/s",
                                "Mañana (+24h)": f"~{q_d1:.1f} m³/s",
                                "Pasado (+48h)": f"~{q_d2:.1f} m³/s",
                                "Ventana útil >=10": f"~{dias_disp * 24:.0f} horas",
                            }
                        )
                    st.dataframe(pd.DataFrame(tabla_rec), width="stretch", hide_index=True)
                    st.caption(
                        "Consejo práctico: si ves una crecida en invierno por la tarde en torno a 18–25 m³/s y la lluvia para de madrugada, "
                        "la mañana siguiente suele ser la ventana más limpia y técnica (11–16 m³/s)."
                    )

            with col_top:
                with st.container(border=True):
                    st.markdown('<div class="section-head">Top 8 mayores crecidas registradas (2010–2025)</div>', unsafe_allow_html=True)
                    st.markdown(
                        '<div class="section-desc">Episodios de mayor caudal medio diario en la estación C8Z1 (picos horarios aún superiores).</div>',
                        unsafe_allow_html=True,
                    )
                    # Seleccionar picos separados al menos 5 días para no repetir días consecutivos de la misma avenida
                    orden_picos = df_hist.sort_values("caudal_diario_m3s", ascending=False)
                    top_eventos = []
                    fechas_sel = []
                    for _, fila_p in orden_picos.iterrows():
                        f_cur = fila_p["fecha"]
                        if all(abs((f_cur - f_prev).days) >= 5 for f_prev in fechas_sel):
                            fechas_sel.append(f_cur)
                            top_eventos.append(
                                {
                                    "Fecha": f_cur.strftime("%d/%m/%Y"),
                                    "Mes": meses_n[int(fila_p["mes"])],
                                    "Temporada": fila_p["anio_hidro"],
                                    "Caudal medio diario": f"{fila_p['caudal_diario_m3s']:.1f} m³/s",
                                }
                            )
                        if len(top_eventos) >= 8:
                            break
                    st.dataframe(pd.DataFrame(top_eventos), width="stretch", hide_index=True)

            # 6) Serie reciente 2 años
            with st.container(border=True):
                st.markdown('<div class="section-head">Pulso reciente del río (últimos 2 años del histórico oficial)</div>', unsafe_allow_html=True)
                ult_2y = df_hist[df_hist["fecha"] >= df_hist["fecha"].max() - pd.Timedelta(days=730)]
                fig_ts = go.Figure()
                fig_ts.add_trace(
                    go.Scatter(
                        x=ult_2y["fecha"], y=ult_2y["caudal_diario_m3s"],
                        mode="lines", line=dict(color=COLOR_PRIMARY, width=1.8), name="Caudal diario real",
                    )
                )
                fig_ts.add_hline(y=UMBRAL_KAYAK_M3S, line_dash="dash", line_color=COLOR_DANGER, line_width=1.8)
                estilo_base_plotly(fig_ts, height=280, bottom_margin=36)
                fig_ts.update_layout(yaxis_title="Caudal diario (m³/s)", showlegend=False)
                st.plotly_chart(fig_ts, width="stretch")


if __name__ == "__main__":
    main()
