# Estructura de la presentación — Examen final (máx. 15 min)

**Hilo conductor:** *"Un tasador que no mira el contexto se equivoca cuando el mercado cambia. Con lo que pasó
en el mercado el mes anterior, el error baja y deja de estar sesgado."*

Formato: PPT ITBA. 14 slides principales (~14 min en total) + anexo. Las figuras están en `reports/figures/`.

---

## 1. Portada (0:15)
- Título: *Nowcasting de alquileres en CABA: precio de un aviso a partir del contexto de mercado (2017–2021)*
- Nombre, materia, fecha.

## 2. Caso de negocio (1:15)
**Mensaje:** estimar el alquiler justo de un departamento en el momento de publicarlo.
- **Usuarios:** inmobiliarias y portales (tasación automática, alerta de avisos fuera de mercado), inquilinos.
- **Variable respuesta:** alquiler mensual en pesos constantes de abr-2021 (se modela su logaritmo).
- **Unidad observacional:** un aviso de alquiler de departamento en CABA.
- **En producción:** cada mes se recalculan las medianas del barrio con los avisos del mes anterior y se tasa cada aviso nuevo al publicarse.
- **Por qué es difícil:** 2018–2021 = devaluación, cepo/brecha, ASPO y Ley de Alquileres (jul-2020). El nivel de precios real se movió ±25%.

## 3. Dataset (1:15)
**Mensaje:** dos fuentes de avisos que empalman sin saltos + datos macro.
- Tabla de fuentes (Zenodo nov-17→dic-19, Properati ene-20→abr-21, Bluelytics, INDEC).
- 142.740 avisos, 48 barrios. Embudo de limpieza → figura `14_embudo_limpieza.png` (pequeña).
- Transformaciones: barrios comerciales → 48 oficiales; deflactado por IPC; USD al oficial del día; amenities, superficie y ambientes extraídos del texto.
- **Limitaciones:** precios de publicación (no de contrato), sin expensas, mensual, termina en abr-2021.

## 4. EDA I — el precio real se mueve mucho (1:15)
**Figura:** `04_evolucion_temporal.png` (precio real por m², oferta y % en USD, con eventos marcados).
- −25% real entre fines de 2017 y fines de 2019: los alquileres corren detrás de la inflación (r = −0.88).
- ASPO: la oferta cae a 785 avisos (abr-2020) y el precio real rebota ~15%; con la ley se estabiliza más alto.

## 5. EDA II — cambio de comportamiento con la ley (1:00)
**Figura:** `19_republicaciones.png`.
- Mismo inmueble re-publicado: antes de la ley el precio real bajaba 6–10% (nominal congelado); desde jul-2020 ≈ 0% → los propietarios indexan.
- Aclarar: coincide con la reapertura post-ASPO → no se pueden separar los efectos.

## 6. EDA III — qué determina el precio (0:45)
**Figuras:** `08_mapa_precios.png` + `11_prima_amenities.png` (lado a lado).
- Superficie (rho 0.84), ubicación (3.3x entre barrios), amenities de categoría (gimnasio +62%, pileta +38%).
- Avisos en USD: ~2x por m² y su prima depende del tipo de cambio (`15_usd_vs_tipo_cambio.png` al anexo).

## 7. Evaluación (1:00)
**Diagrama:** línea de tiempo con train / validación / test y las 5 ventanas de backtesting.
- Partición **temporal**: train feb-18→ago-20, validación sep→dic-20, test ene→abr-21 (no se tocó hasta el final).
- **Backtesting de origen móvil:** 5 ventanas de 4 meses (may-19→dic-20), entrenamiento expansivo.
- **Métrica:** MdAPE (error % mediano) — interpretable para el negocio; además MAPE, % de avisos dentro de ±20% y sesgo.
- Anti-leakage: features de mercado sólo con meses anteriores.

## 8. Baseline (1:00)
- **Heurística de mercado:** mediana de $/m² del barrio en los 3 meses previos × superficie → MdAPE 17.8% (backtesting), 18.1% (test).
- **LightGBM sólo estructural** (superficie, ambientes, barrio, amenities): 15.8%.
- Mensaje: un modelo sin contexto falla **con sesgo** cuando cambia el nivel de precios (+12% en 2019).

## 9. Selección de modelos (1:30)
**Tabla/gráfico de barras** del recorrido (de `reports/seleccion/resumen_seleccion.md`):

| Paso | MdAPE backtesting |
|---|---|
| Heurística $/m² barrio | 17.8% |
| LightGBM sólo estructural | 15.8% |
| + features temporales | 12.7% |
| + historial del inmueble, sin macro ni mes del año | **11.95%** |
| + tuning (40 trials Optuna) | 11.90% (no adoptado) |

- Familias: LightGBM ≈ CatBoost ≈ HistGB (12.7%); XGBoost 13.2%; Ridge colapsa (44% en una ventana). LightGBM por velocidad (1.5 min vs 35 min).
- Ablaciones: el mercado rezagado es lo que más aporta; las macro *empeoran* (el mercado rezagado ya captura el contexto).
- Tuning: +0.05 pp con el doble de árboles → se mantiene el modelo simple.
- Hipótesis probada y descartada: variables de **atraso frente a la inflación** e inflación/dólar acumulados a 12–24 meses no mejoran (12.0% vs 11.95%): el rezago ya está en los precios recientes del barrio.

## 10. Modelo final (1:15)
**Figura:** `test_pred_vs_obs_importancia.png`.
- LightGBM, 38 features: estructurales + mercado rezagado del barrio y CABA + régimen (ley, ASPO) + historial del inmueble.
- Entrenado con feb-18→dic-20 (123.839 avisos). Determinista y reproducible.
- **Test:** MdAPE 13.1% · MAPE 17.5% · 69% de los avisos con error ≤ ±20% · sesgo +1.4%.
- Mejor en monoambientes (10.5%) y re-publicados (10.4%); peor en 4+ ambientes (19.4%).

## 11. Lectura honesta del test (0:45)
**Figura:** `test_comparacion_baselines.png`.
- En test el modelo sólo estructural queda cerca (13.3%): ene-abr 2021 tuvo un nivel de precios parecido al promedio de entrenamiento.
- El valor de las features temporales está en la **robustez**: en las ventanas donde el mercado cambió de nivel, bajan el error 3 pp y el sesgo de 8% a 2%.

## 12. Extensión: ¿se puede pronosticar el mercado? (1:00)
**Figura:** `forecasting/figuras/f1_caba_pronostico_vs_real.png` (panel de 3 meses).
**Mensaje:** pronosticar a futuro funciona mientras el mercado es estable, pero se rompe con los quiebres; tasar con lo último observado es más robusto.
- Experimento aparte: nivel del $/m² real de 25 barrios + CABA, pronóstico a 1, 3 y 6 meses, backtesting con purga y test ene-abr 2021.
- **Mercado estable (2019):** LightGBM le gana al "igual que el último mes" por 18% / 26% / 42% (h = 1 / 3 / 6).
- **Desde el ASPO:** los modelos siguen pronosticando la caída de 2018-19 y quedan peor que el ingenuo a 3 y 6 meses.
- **Test 2021:** no le gana al ingenuo (en CABA pierde en los 3 horizontes); sesgo negativo persistente.
- La inflación rezagada aporta poco (h = 3: 6.23% → 6.13%), igual que en el nowcasting.

## 13. Limitaciones y mejoras (1:00)
- **Avisos en USD:** sobreestimados +12% en test (la brecha bajó en 2021). Mejora: features cambiarias sólo para ese segmento o un modelo aparte.
- Precio de publicación ≠ precio de cierre; sin expensas.
- Ley y pandemia confundidas → no se puede atribuir causalidad.
- Datos hasta 2021: para producción, scrapear Zonaprop/Argenprop y reentrenar mensualmente; cubrir la derogación (DNU 70/2023).
- Más features: distancia a subte y parques (datos abiertos GCBA), embeddings del texto, fotos.

## 14. Conclusiones (0:45)
1. Con lo que pasó en el mercado el mes anterior, el error baja (15.8% → 12.0% en backtesting) y deja de estar sesgado.
2. Validar en una sola ventana engaña: el backtesting en varias ventanas cambió las conclusiones.
3. El mercado de alquileres cambió de comportamiento en 2020: los propietarios pasaron a indexar por inflación.
4. Tasar con el mercado recién observado (nowcasting) es más robusto que pronosticarlo: el forecasting se rompe con los quiebres.
5. Modelo final: 13.1% de error mediano en avisos de 2021, 7 de cada 10 dentro de ±20%.

---

## Anexo (para responder preguntas)
- A1. Diccionario de variables (resumen de `docs/diccionario_variables.md`).
- A2. Faltantes por fuente y por qué se descartaron baños/dormitorios/antigüedad/expensas (`01_faltantes_por_fuente.png`).
- A3. Prima de los avisos en USD vs. tipo de cambio (`15_usd_vs_tipo_cambio.png`).
- A4. Índice por ambientes y por comuna (`17_indice_por_ambientes.png`, `09_evolucion_por_comuna.png`).
- A5. Drift entre particiones (`21_drift_psi.png`).
- A6. Tabla completa de ablaciones y MdAPE por ventana (`reports/seleccion/`).
- A7. Error en test por segmento (`reports/test/error_por_segmento_test.csv`).
- A8. Hiperparámetros del modelo final (`reports/seleccion/config_final.json`).
- A9. Forecasting: diseño (momento de emisión, purga), tablas de backtest y test con sesgo y piso de ruido (`forecasting/README.md`), error por horizonte y período (`forecasting/figuras/f2_error_por_horizonte_y_periodo.png`).

## Preguntas probables y respuesta corta
- **¿Por qué precio real y no nominal?** Con 40–50% de inflación anual el nominal se mueve sólo por la inflación; el real aísla el mercado.
- **¿Por qué log?** El precio es muy asimétrico (skew 4.9 → 1.5) y el error relativo es lo que importa.
- **¿Hay leakage?** No: todas las features de mercado usan meses anteriores; las macro, el mes anterior; el test nunca se usó para decidir.
- **¿Por qué sacaron las macro si el EDA mostraba correlación −0.88 con la inflación?** Esa información ya está en las medianas recientes del barrio; las macro casi identifican el período y hacen que el modelo sobreajuste a él.
- **Si los alquileres corren detrás de la inflación, ¿por qué no usan la inflación rezagada?** Se probó: atraso real del barrio a 12/24 meses, inflación acumulada 6/12/24 meses y dólar a 12 meses. No mejoran el error (12.0% vs 11.95%) porque las medianas de los meses previos ya son precios que reaccionaron a esa inflación. La inflación acumulada sí baja el sesgo (1.5% → 1.0%).
- **¿Esto es nowcasting o forecasting?** Nowcasting: se tasa cada aviso en el mes en que se publica, con información hasta el mes anterior. El forecasting (pronóstico a 1-6 meses por barrio) se probó aparte: funciona con el mercado estable pero no supera al ingenuo tras los quiebres de 2020 ni en el test.
- **¿Cómo evitaron usar el futuro en el forecasting?** El pronóstico desde el mes m se emite a mitad de m+1 (ya salió el IPC de m); un chequeo automático reconstruye las features truncando los datos en cada origen y da diferencia 0; en el backtesting se purgan h meses entre entrenamiento y evaluación.
- **¿Por qué MdAPE?** Es interpretable ("la mitad de los avisos se tasa con error menor a 13%") y robusto a outliers de carga.
- **¿Cómo funcionaría en producción?** Script mensual: descarga avisos, recalcula medianas del barrio, reentrena y tasa los nuevos avisos.
- **¿Qué pasa con la derogación de la ley?** Fuera del período de datos; el panel del IDECBA (serie oficial por barrio 2018–2026) permitiría estudiarla.
- **¿El 20% de re-publicaciones no es leakage?** No: el modelo usa sólo publicaciones anteriores del mismo inmueble, información que existe al momento de tasar.
