# Informe de Auditoría Predictiva y Plan de Mejora hacia el 95% — Río Leitzaran (C8Z1)
**Generado:** `2026-11-27 10:35` | **Objetivo operativo:** `>= 95.0%` de acierto en umbral kayak (`10 m³/s`)

---

## 1. Resumen Ejecutivo de Precisión
- **Precisión acumulada (>10 m³/s):** **86.5%** (+8.5 puntos hasta el 95%)
- **Horas reales auditadas:** `37` h | **MAE total:** `4.579 m³/s` | **RMSE:** `6.742 m³/s`
- **Balance de días evaluados (2 días):** `0` Éxitos · `1` Aceptables · `1` Fracasos / a pulir
- **Matriz Kayak (`10 m³/s`):** Aciertos Navegable (`TP=16`) · Aciertos Bajo (`TN=16`) · Falsas Alarmas (`FP=5`) · Bajadas Perdidas (`FN=0`)

## 2. Diagnóstico Técnico: ¿Dónde Están los Errores?
- **Error Meteorológico (lluvia prevista):** `70.9%` (MAE atribuible: `6.02 m³/s`)
- **Error Hidrológico Puro (lluvia real -> caudal):** `29.1%` (MAE puro: `2.47 m³/s`)
- **Error medio en picos de crecida:** `7.0 m³/s` | **Desfase temporal medio:** `1.0 h`
- **Conclusión automática:** El 71% del error viene de la previsión de lluvia: la ponderación dinámica de los 5 proveedores meteo es la palanca prioritaria.

## 3. Diario de Éxitos y Fracasos Predictivos (Día a Día)
| Fecha | Veredicto | Acierto >10 | Pico Real | Pico Pred. | Error Pico | Clasificación Kayak | Causa Raíz |
|---|---|---:|---:|---:|---:|---|---|
| 2026-11-27 | **FRACASO** | 60.0% | 9.47 | 12.92 | +3.45 m³/s | Falsa Alarma (FP) | Error hidrológico: respuesta de cuenca sobrestimó el pico en +3.5 m³/s. |
| 2026-11-26 | **ACEPTABLE** | 100.0% | 28.02 | 41.46 | +13.44 m³/s | Acierto Navegable (TP) | Error meteo (85%): la lluvia prevista sobrestimó la crecida (peor: AROME HD). |

## 4. Rendimiento y Pesos Actuales de los 5 Proveedores Meteorológicos
_Fuente de referencia de lluvia:_ `autocalibrado (53h · ref: pluviómetro C8Z1 + Leitza)`

| Proveedor | Peso Global | Peso N/NW | MAE Lluvia (mm/h) | Sesgo (Pred/Real) |
|---|---:|---:|---:|---:|
| Météo-France (AROME HD 1.3km + ARPEGE) | 13.1% | 13.5% | 1.73 | 1.31x |
| DWD Alemania (ICON-EU 7km) | 18.5% | 19.0% | 0.94 | 0.59x |
| ECMWF Europa (IFS HRES) | 23.3% | 22.6% | 0.63 | 0.62x |
| UK Met Office (Unified Model) | 22.2% | 22.1% | 0.68 | 0.78x |
| MET Norway (API Oficial directa) | 22.9% | 22.8% | 0.64 | 0.73x |

## 5. Plan Priorizado de Mejoras para Alcanzar el 95%
### 1. [ALTA] Meteorología (5 Proveedores)
- **Qué hemos detectado:** El 71% del error total proviene de la previsión de lluvia. El mayor error proviene de **Météo-France (AROME HD 1.3km + ARPEGE)** (MAE `1.73 mm/h` (sesgo 1.31x)), cuyo peso ya ha sido reducido automáticamente al `13.1%`.
- **Mejora propuesta:** Mantener la auditoría diaria para consolidar pesos dinámicos por dirección de viento (N/NW vs otros) y añadir un corrector multiplicativo de sesgo individual por proveedor si mantiene sesgo >20% tras 7 días.
- **Impacto estimado:** _+4 a +7 puntos en precisión >10 m³/s_

### 2. [ALTA] Calibración Umbral 10 m³/s (Falsas Alarmas)
- **Qué hemos detectado:** Se han registrado 5 horas de falsa alarma (predijo >=10 m³/s y el río quedó por debajo) frente a 0 bajadas perdidas.
- **Mejora propuesta:** El factor adaptativo ya está reduciendo la sobreestimación en suelo saturado. Como regla operativa hasta superar el 95%, exige al menos **65% de probabilidad** en la curva de probabilidad horaria antes de confirmar salida de kayak.
- **Impacto estimado:** _Reducción >50% en falsas alarmas de desplazamiento_

### 3. [MEDIA-ALTA] Forma y Magnitud Real de Crecidas Horarias
- **Qué hemos detectado:** Error medio en magnitud de pico de `7.00 m³/s` (desfase medio `1.0h`).
- **Mejora propuesta:** El modelo base se entrenó con 15 años de medias diarias desagregadas. Reentrenar LightGBM periódicamente con las horas 100% reales capturadas de DFG C8Z1 (ahora con peso 3.0x automático) o cargar el histórico horario oficial de Gipuzkoa/Navarra.
- **Impacto estimado:** _Reducción del 30-50% del error de pico en avenidas rápidas_

### 4. [MEDIA] Aprendizaje Profundo (Reentrenamiento LightGBM)
- **Qué hemos detectado:** Tienes 50 horas reales 100% horarias de C8Z1 acumuladas en `observaciones_reales.csv`.
- **Mejora propuesta:** Pulsa **'Reentrenar LightGBM con datos reales'** en el dashboard (recomendado cada semana o tras cada crecida) para incorporar estas crecidas reales con peso 3.0x dentro del modelo.
- **Impacto estimado:** _Mejora progresiva del error hidrológico puro cada semana_

### 5. [MEDIA] Muestra de Auditoría Diaria
- **Qué hemos detectado:** Solo hay 2 día(s) auditado(s) hasta ahora; se necesitan 10–14 días variados (seco + 2-3 frentes) para estabilizar pesos y sesgos.
- **Mejora propuesta:** Ejecutar `predecir_hoy.py` y `auditar_errores.py --sincronizar-dfg` de forma automática cada día (08:00 y 20:00) mediante `activar_auditoria_diaria.bat` o `/schedule`.
- **Impacto estimado:** _Convergencia estable hacia el objetivo >95% en 2-3 semanas_
