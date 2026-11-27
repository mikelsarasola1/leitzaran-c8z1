# Sistema Predictivo y Autocalibrable de Caudal — Río Leitzaran (Estación C8Z1)

Pipeline local en Python a **resolución horaria** para predecir el caudal en m³/s del río Leitzaran en la estación de aforo **C8Z1 (Diputación Foral de Gipuzkoa)** para las próximas **72 horas**, detectar con antelación exacta cuándo supera los **10 m³/s** (umbral mínimo navegable en kayak) y autocalibrarse día a día con los datos reales observados.

---

## 1. Arquitectura del Proyecto

```text
leitzaran_caudal/
├── config.py                                # Coordenadas (Leitza/Berastegi), constantes físicas y rutas
├── features.py                              # Ingeniería de variables hidrológicas compartida (sin train/serve skew)
├── requirements.txt                         # Dependencias Python
├── datos_historicos/
│   ├── c8z1_caudal_diario_2010_2025.csv     # Histórico real DFG C8Z1 (15 años hidrológicos adjuntados)
│   ├── ingestar_datos.py                    # Ingesta flexible, limpieza, cruce horario y generador físico
│   ├── dataset_maestro_leitzaran.parquet    # Dataset maestro horario limpio (generado)
│   └── dataset_maestro_leitzaran.csv        # Copia CSV del dataset maestro (generado)
├── entrenar_modelo.py                       # Entrenamiento LightGBM + TimeSeriesSplit + validación +6/+24/+48/+72h
├── modelos/
│   ├── modelo_leitzaran.pkl                 # Modelo entrenado + bandas empíricas de incertidumbre
│   └── metricas_entrenamiento.json          # MAE, RMSE, NSE, acierto >10 m³/s e importancia de variables
├── predecir_hoy.py                          # Consulta Open-Meteo (ICON-D2 + AROME), Q0 C8Z1 y autocalibración
├── historial_predicciones/
│   ├── log_predicciones.csv                 # Histórico acumulativo de todas las predicciones horarias
│   ├── observaciones_reales.csv             # Lecturas reales C8Z1 registradas cada día
│   ├── estado_calibracion.json              # Factores adaptativos (Global, N/NW, Saturado/Seco) y precisión real
│   └── ultima_prediccion_72h.csv            # Curva horaria de la última ejecución
├── dashboard.py                             # Dashboard interactivo local (Streamlit + Plotly)
└── dashboard_leitzaran.html                 # Informe HTML interactivo generado automáticamente
```

---

## 2. Reglas Físicas de la Cuenca Incorporadas

- **Cuenca torrencial rápida (124 km², Tc 3–6 h):** Lags horarios de lluvia a `1h, 2h, 3h, 4h, 5h, 6h, 12h, 24h` + ventana de concentración `lluvia_ventana_tc_3_6h`.
- **Caudal base y curva de recesión ($Q_0$):** Lags de caudal (`1h..24h`), derivadas `dQ_1h`, `dQ_3h`, `dQ_6h` y ratios de rama ascendente/descendente en espacio log-diferencial $\Delta \log(1 + Q_t)$.
- **Saturación previa del suelo:** Lluvia efectiva acumulada a **3 días (72h)**, **7 días (168h)** y **15 días (360h)** + índice exponencial `api_suelo` + interacciones no lineales lluvia × saturación.
- **Efecto orográfico viento N/NW:** Variable `viento_nnw_score` (máxima en 335° NNW) e interacción `lluvia_x_nnw` para capturar la sobre-descarga real en cabecera con entradas de norte/noroeste.
- **Cota de nieve en cabecera (475 m – 900 m):** Descuento automático de la fracción retenida como nieve cuando la temperatura baja de `1.5 °C` en Leitza o cotas altas (estimadas con gradiente `-0.65 °C / 100 m`), más balance de manto nival (`manto_nival_mm`) y aporte por deshielo (`deshielo_mm`).

---

## 3. Instalación y Puesta en Marcha Rápida

```bash
# 1. Crear entorno virtual (recomendado)
python -m venv .venv
.\.venv\Scripts\activate      # Windows PowerShell

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Construir dataset maestro horario (usa tu histórico real C8Z1 + Open-Meteo Archive o CSV horarios)
python datos_historicos/ingestar_datos.py

# 4. Entrenar modelo y ver métricas (MAE, RMSE, NSE, % acierto >10 m³/s a +6h/+24h/+48h/+72h)
python entrenar_modelo.py

# 5. Ejecutar predicción de hoy a 72h (ICON-D2 + AROME) y autocalibración
python predecir_hoy.py
# (O pasando el caudal actual manual si el portal de Gipuzkoa bloquea scraping:)
python predecir_hoy.py --caudal_actual 6.8 --caudal_hace_6h 4.9

# 6. Abrir dashboard visual local
streamlit run dashboard.py
```

---

## 4. Qué Columnas Exactas Espera `ingestar_datos.py` para los CSV Oficiales

`ingestar_datos.py` funciona en **3 modos automáticos por orden de prioridad**:

### Prioridad 1 — CSV Horarios Oficiales (`gipuzkoa.eus` + `meteo.navarra.es`)
Cuando descargues los históricos **horarios** (o diezminutales) oficiales y los pegues dentro de `datos_historicos/`, el script los detectará automáticamente si tienen extensión `.csv` (pueden usar `;` o `,`, coma decimal `12,45` o punto `12.45`, y codificación UTF-8 o Latin-1).

#### A) Archivo de Aforo Horario C8Z1 (`gipuzkoa.eus`)
Ejemplo de nombre sugerido: `datos_historicos/c8z1_caudal_horario.csv`

| Columna requerida | Nombres admitidos automáticamente | Ejemplo |
|---|---|---|
| **Fecha/Hora** | `timestamp`, `fecha_hora`, `datetime`, o dos columnas separadas `Fecha` + `Hora` | `2024-11-18 14:00:00` o `18/11/2024` + `14:00` |
| **Caudal (m³/s)** | `caudal_m3s`, `caudal`, `aforo`, `q_m3s`, `valor` | `14,35` o `14.35` |

Ejemplo válido:
```csv
Fecha;Hora;Caudal_m3s
18/11/2024;13:00;9,42
18/11/2024;14:00;11,85
18/11/2024;15:00;15,10
```
*(Si el CSV de Gipuzkoa viene cada 10 o 15 minutos, `ingestar_datos.py` lo promedia automáticamente a paso horario exacto).*

#### B) Archivo Meteorológico Horario de Leitza (`meteo.navarra.es`)
Ejemplo de nombre sugerido: `datos_historicos/leitza_meteo_horaria.csv`

| Columna | Obligatoria | Nombres admitidos automáticamente | Unidades |
|---|---|---|---|
| **Fecha/Hora** | Sí | `timestamp`, `fecha_hora`, o `Fecha` + `Hora` | `DD/MM/YYYY HH:MM` o ISO |
| **Precipitación Leitza** | Sí | `precip_leitza_mm`, `precipitacion`, `lluvia`, `pluvio`, `mm` | `mm` (si es diezminutal, se **suma** por hora) |
| **Temperatura Leitza** | Muy recomendada | `temp_leitza_c`, `temperatura`, `t_med`, `temp` | `°C` |
| **Dirección del viento** | Muy recomendada | `wind_dir_deg`, `dir_viento`, `direccion_viento`, `dd` | Grados `0–360°` (0/360=N, 315=NW) |
| **Precipitación Berastegi** | Opcional | `precip_berastegi_mm` (si falta se estima `0.90 × Leitza`) | `mm` |
| **Nieve (snowfall)** | Opcional | `snowfall_cm`, `nieve` | `cm` |

Ejemplo válido:
```csv
Fecha;Hora;Precipitacion_mm;Temperatura_C;Direccion_Viento_deg
18/11/2024;10:00;4,2;6,8;325
18/11/2024;11:00;6,5;6,4;335
18/11/2024;12:00;5,1;6,1;340
```

### Prioridad 2 — Histórico Diario Real C8Z1 (ya incluido) + Open-Meteo Archive Horario
Mientras no pegues los CSV horarios de Prioridad 1, `ingestar_datos.py` utiliza automáticamente el archivo real que ya has adjuntado (`datos_historicos/c8z1_caudal_diario_2010_2025.csv`, 15 años hidrológicos completos), descarga la meteorología horaria real de Leitza y Berastegi desde Open-Meteo Archive y desagrega físicamente los caudales diarios reales a resolución horaria conservando exactamente la media diaria observada en C8Z1.

### Prioridad 3 — Generador Físico Sintético (Offline)
Si ejecutas con `--forzar-sintetico` o sin acceso a internet, genera un dataset horario sintético realista basado en todas las reglas físicas del Leitzaran y calibrado al rango real de C8Z1.

---

## 5. Flujo Diario Multi-Proveedor (5 Agencias), Tiempo Real DFG y Auditoría de Errores

### Los 5 Proveedores Meteorológicos Independientes
`proveedores_meteo.py` consulta simultáneamente **5 agencias meteorológicas independientes** para **Leitza (43.078, -1.915)** y **Berastegi (43.124, -1.979)**:
1. **Météo-France (AROME HD 1.3 km + ARPEGE)** — `meteofrance_arome_france_hd` (0–47h) + `meteofrance_seamless` (48–72h).
2. **DWD Alemania (ICON-EU 7 km)** — `icon_eu`.
3. **ECMWF Europa (IFS HRES 0.25°)** — `ecmwf_ifs025`.
4. **UK Met Office Reino Unido (Unified Model)** — `ukmo_seamless`.
5. **MET Norway (API Oficial Directa `api.met.no`)** — `locationforecast/2.0/compact` (servidor independiente).

### Lectura Automática en Tiempo Real de C8Z1 (`dfg_realtime.py`)
Al ejecutar `python predecir_hoy.py` (sin argumentos), el sistema descarga automáticamente la tabla diezminutal oficial de la estación **C8Z1 (LEITZARAN)** desde `gipuzkoa.eus`, obtiene el caudal instantáneo ($Q_0$) y la trayectoria horaria real de las últimas 24 horas, y guarda todas las horas reales en `historial_predicciones/observaciones_reales.csv`.

### Auditoría Post-Mortem (`auditar_errores.py`)
```bash
# Sincronizar C8Z1 de hoy, separar Error Meteo vs. Error Hidrológico y recalibrar pesos de los 5 proveedores
python auditar_errores.py --sincronizar-dfg

# Importar en bloque un CSV horario/diezminutal oficial de C8Z1 y reentrenar LightGBM
python auditar_errores.py --importar-c8z1 datos_historicos/c8z1_reciente.csv --reentrenar
```
