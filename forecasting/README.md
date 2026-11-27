# Experimento: forecasting del alquiler real por barrio

Experimento **aparte** del modelo principal (nowcasting). No modifica nada del proyecto: sólo lee
`data/processed/avisos_modelo.parquet` y `data/processed/macro_mensual.parquet`, y escribe dentro de `forecasting/`.

## Pregunta
¿Se puede **pronosticar** el nivel del alquiler real de un barrio a 1, 3 y 6 meses con lo que se sabe hoy
(evolución reciente del barrio y de CABA, oferta, régimen, inflación y dólar)? En particular: si los alquileres
corren detrás de la inflación, ¿la inflación pasada ayuda a anticipar el precio futuro?

## Diseño
- **Unidad:** zona × mes. 25 barrios con oferta suficiente (mediana ≥ 25 avisos/mes, calculada **sólo con meses hasta dic-2020**) + CABA agregada. 42 meses (nov-2017 a abr-2021).
- **Nivel:** mediana del log($/m² real, pesos de abr-2021) de los avisos publicados **en pesos** con superficie (los avisos en USD se excluyen: su peso varía entre 6% y 17% y meten ruido de composición).
- **Momento de emisión:** el pronóstico "desde *m*" se emite a **mitad de *m*+1**. Ya cerraron los avisos de *m*, ya salió el IPC de *m* y se conoce el dólar de *m*. Todas las features usan información hasta *m* inclusive.
  `01_panel.py` lo **verifica**: reconstruye el panel truncando los datos en cada origen y comprueba que las features son idénticas (diferencia máxima 0).
- **Target (pronóstico directo, un modelo por horizonte):** `nivel(m+h) − media_3_meses(m)`.
- **Features:** serie propia (variaciones a 1, 3, 6 y 12 meses, volatilidad, prima vs. CABA), CABA, oferta, régimen (ley, ASPO), inflación a 1, 3, 6, 12 y 24 meses y su aceleración, dólar oficial y blue, brecha, tipo de cambio real.
- **Partición por mes objetivo, alineada con el proyecto principal:**
  - **Backtesting (selección):** objetivos may-2019 a dic-2020. Origen móvil con re-entrenamiento; en cada origen *o* se entrena sólo con orígenes ≤ *o*−*h* (purga de *h* meses: ningún target de entrenamiento cae en la ventana evaluada).
  - **Test:** objetivos ene-abr 2021. Un modelo por horizonte entrenado con targets ≤ dic-2020. **Muy pocos datos:** 4 meses × ~26 zonas por horizonte (h=6 usa orígenes jul-oct 2020) → resultados indicativos; se prioriza h = 1 y 3.
- **Referencias:** ingenuo "igual que el último mes" (random walk) e ingenuo sobre la media de 3 meses.
- **Piso de ruido:** la mediana mensual de un barrio tiene un error estándar muestral (`se`, bootstrap) de ~3.3% (CABA ~0.6%). Aunque un modelo acertara el nivel verdadero, su MAE contra la mediana observada sería E|ruido| = √(2/π)·se ≈ **0.80·se** (≈ 3.7% en barrios y 0.65% en CABA, con el `se` de cada mes objetivo). Se reporta MAE / piso.

## Resultados

**Backtesting, MAE en % del nivel (todas las zonas), según cuándo cae el mes pronosticado:**

| Horizonte | Régimen estable (antes del ASPO): ingenuo | Régimen estable: LightGBM | Con quiebres (ASPO y después): ingenuo | Con quiebres: LightGBM + inflación | Con quiebres: combinación |
|---|---|---|---|---|---|
| 1 mes | 4.3 | **3.5** | 5.5 | 5.6 | **5.3** |
| 3 meses | 4.8 | **3.6** | **8.2** | 9.0 | 8.3 |
| 6 meses | 7.1 | **4.1** | **12.0** | 17.1 | 14.2 |

En el régimen estable el LightGBM es "serie propia"; con inflación da casi lo mismo (3.5 / 3.6 / 4.1).

**Backtesting por alcance (todo el período, MAE %):**

| | Barrios h=1 | h=3 | h=6 | CABA h=1 | h=3 | h=6 |
|---|---|---|---|---|---|---|
| Ingenuo (último mes) | 4.98 | 6.50 | 9.46 | **2.09** | **4.17** | 7.74 |
| LightGBM serie propia | **4.46** | 6.26 | 10.43 | 2.49 | 5.32 | 10.25 |
| LightGBM serie + régimen | **4.46** | 6.23 | 10.43 | 2.56 | 5.23 | 10.25 |
| LightGBM serie + régimen + inflación | 4.53 | 6.13 | 10.20 | 2.53 | 5.13 | 9.94 |
| Combinación (ingenuo + LightGBM inflación) | 4.50 | **5.94** | **8.95** | 2.17 | 4.20 | **7.52** |

En negrita, el mínimo de cada columna entre todos los modelos probados.
**Selección:** se elige por horizonte el menor MAE con **todas las zonas juntas** (25 barrios + CABA), así que puede diferir del mejor de cada alcance. Elegidos: LightGBM serie propia (h=1) y la combinación (h=3 y h=6).

**Test (ene-abr 2021, sólo el elegido vs. ingenuo):**

| h | Alcance | n | Ingenuo MAE % | Ingenuo sesgo % | Elegido MAE % | Elegido sesgo % | Elegido MAE / piso |
|---|---|---|---|---|---|---|---|
| 1 | barrios | 87 | **4.46** | −0.5 | 4.50 | −1.5 | 1.2 |
| 3 | barrios | 89 | 5.03 | −0.2 | **4.94** | −1.2 | 1.3 |
| 6 | barrios | 89 | **5.75** | −2.0 | 6.20 | −4.1 | 1.7 |
| 1 | CABA | 4 | **1.27** | −0.3 | 2.30 | −0.7 | 3.5 |
| 3 | CABA | 4 | **2.34** | +0.9 | 2.68 | 0.0 | 4.1 |
| 6 | CABA | 4 | **1.05** | −0.4 | 2.90 | −2.9 | 4.4 |

Tablas completas en `resultados/`: `backtest_resumen_barrios.csv`, `backtest_resumen_CABA.csv`, `backtest_mae_por_periodo.csv`, `test_resumen.csv`.

## Lectura

1. **Con un régimen estable, el pronóstico funciona y mejora mucho al ingenuo:** −18% de error a 1 mes, −26% a 3 meses y −42% a 6 meses. El modelo aprende la dinámica 2018-2019: el alquiler real cae sostenidamente mientras corre la inflación.
2. **Los quiebres de 2020 lo rompen.** El ASPO y la Ley de Alquileres invirtieron la tendencia (+15% real). Los modelos, entrenados con la caída de 2018-2019, siguieron pronosticando caída (`figuras/f1_caba_pronostico_vs_real.png`) y a 3-6 meses quedan peor que el ingenuo. Con 3.5 años de datos no hay ejemplos previos de un quiebre así.
3. **La hipótesis del rezago tiene un respaldo chico.** Para aislar el aporte de la inflación se compara "serie + régimen" contra "serie + régimen + inflación": barrios h=3 6.23% → 6.13% y h=6 10.43% → 10.20%; CABA h=3 5.23% → 5.13%. A 1 mes no mejora (4.46% → 4.53% en barrios) y en el régimen estable tampoco. En la importancia del modelo a 3 meses domina la dinámica reciente de CABA; la inflación acumulada a 24 meses es la feature macro más relevante (~6% de la ganancia, `figuras/f3_importancia_h3.png`). El dólar agrega poco.
4. **Test (ene-abr 2021, n chico):**
   - **CABA (n = 4): el elegido pierde contra el ingenuo en los tres horizontes** (2.30 vs. 1.27; 2.68 vs. 2.34; 2.90 vs. 1.05).
   - **Barrios:** empate a 1 y 3 meses (4.50 vs. 4.46; 4.94 vs. 5.03) y peor a 6 meses (6.20 vs. 5.75).
   - **Sesgo negativo persistente en barrios** (−1.5 / −1.2 / −4.1%, contra −0.5 / −0.2 / −2.0% del ingenuo): los modelos siguen extrapolando la caída de 2018-2019 también en 2021, cuando el mercado ya estaba estable en el nuevo nivel.
   - En barrios el error del elegido está en **1.2-1.7 veces el piso de ruido**: hay algo de margen, pero poco; mejores modelos no deberían bajar mucho más el error con estos datos.
5. **Combinar** ingenuo y modelo es lo más robusto en el backtesting de barrios (mejor a 3 y 6 meses) y el que menos sufre en los quiebres, aunque en el test no le gana al ingenuo.
6. **Relación con el modelo principal:** el nowcasting se adapta solo porque cada mes usa las medianas recién observadas; un pronóstico a 3-6 meses queda atado a la tendencia del pasado. Refuerza que el caso de negocio sea tasar al publicar y no anticipar el mercado.

## Limitaciones
- 42 meses y un solo gran quiebre: los resultados del período post-ASPO dependen mucho de ese episodio.
- Muchos modelos comparados sobre el mismo backtesting: diferencias chicas (< 0.3 pp) no son concluyentes. El test es muy chico.
- El nivel de cada barrio es una mediana simple (no ajustada por calidad): los cambios de composición agregan ruido.
- Los precios están expresados en pesos de abr-2021: es un factor constante, no afecta las variaciones ni los errores, pero en tiempo real se usaría la última base disponible.
- Pronóstico en términos reales: para pasarlo a pesos corrientes hace falta además un pronóstico de inflación.

## Cómo correrlo
```bash
py forecasting/01_panel.py      # panel zona x mes + chequeo de no-leakage -> forecasting/data/panel.parquet
py forecasting/02_backtest.py   # backtesting y test (~2 min)
py forecasting/03_figuras.py    # figuras en forecasting/figuras/
```
