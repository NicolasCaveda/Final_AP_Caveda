# Selección de modelos

**Esquema:** backtesting de origen móvil, 5 ventanas de 4 meses (may-2019 a dic-2020), entrenamiento expansivo desde feb-2018.
El test (ene-abr 2021) no se usó para ninguna decisión. Métrica principal: MdAPE (error porcentual mediano) promedio entre ventanas;
secundarias: peor ventana, MAPE y sesgo absoluto.

## 1. Familias de modelos (mismas 39 features)
| experimento | n_features | MdAPE_prom | MdAPE_peor | MAPE_prom | sesgo_abs_prom | segundos |
|---|---|---|---|---|---|---|
| LightGBM | 39 | 12.69 | 14.33 | 17.28 | 2.02 | 92 |
| CatBoost | 39 | 12.72 | 14.13 | 17.34 | 2.52 | 2132 |
| HistGradientBoosting | 39 | 12.73 | 14.31 | 17.34 | 1.88 | 156 |
| XGBoost | 39 | 13.17 | 14.61 | 17.8 | 3.24 | 134 |
| B0 heurística $/m² barrio | 39 | 17.8 | 18.73 | 24.63 | 2.49 | 2 |
| Ridge | 39 | 19.99 | 44.25 | 24.75 | 9.15 | 9 |

Los tres boosting empatan; **LightGBM** gana en promedio y es el más rápido (CatBoost tarda 35 min). Ridge colapsa en sep-dic 2019 (44%) al extrapolar cuando aparece la brecha cambiaria.

## 2. Ablaciones (LightGBM)
| experimento | n_features | MdAPE_prom | MdAPE_peor | MAPE_prom | sesgo_abs_prom |
|---|---|---|---|---|---|
| + historial + otras candidatas | 45 | 12.35 | 13.97 | 16.78 | 2.16 |
| + historial del inmueble | 42 | 12.38 | 14.25 | 16.87 | 1.81 |
| sin macro | 33 | 12.48 | 13.89 | 16.8 | 1.56 |
| + otras candidatas | 42 | 12.57 | 14.16 | 17.13 | 2.16 |
| sin mes_del_anio | 38 | 12.63 | 14.27 | 17.11 | 1.48 |
| sin régimen (ley, ASPO) | 37 | 12.66 | 14.36 | 17.24 | 2.08 |
| completo (estructural + temporal) | 39 | 12.69 | 14.33 | 17.28 | 2.02 |
| sin sup_faltante | 38 | 12.72 | 14.4 | 17.39 | 1.98 |
| sin lat/lon | 37 | 13.07 | 14.68 | 17.75 | 1.89 |
| sin publicado_usd | 38 | 13.13 | 14.56 | 18.5 | 2.25 |
| sin mercado rezagado | 32 | 13.71 | 15.64 | 18.54 | 5.16 |
| solo estructural | 23 | 15.81 | 19.01 | 20.18 | 8.36 |

Inmuebles nuevos vs re-publicados:

| modelo | inmueble | n | MdAPE | MAPE | sesgo |
|---|---|---|---|---|---|
| completo | nuevo | 51274 | 12.42 | 16.9 | 2.09 |
| completo | re-publicado | 10258 | 12.53 | 16.91 | 2.97 |
| + historial | nuevo | 51274 | 12.41 | 16.9 | 1.91 |
| + historial | re-publicado | 10258 | 10.57 | 14.31 | 1.51 |

## 3. Combinaciones y set final de features
| experimento | n_features | MdAPE_prom | MdAPE_peor | MAPE_prom | sesgo_abs_prom |
|---|---|---|---|---|---|
| C: B sin mes_del_anio | 38 | 11.95 | 13.32 | 16.09 | 1.49 |
| E: C sin régimen | 36 | 12.01 | 13.47 | 16.13 | 1.37 |
| B: A sin macro | 39 | 12.06 | 13.48 | 16.31 | 1.45 |
| F: C sin sup_faltante | 37 | 12.06 | 13.5 | 16.25 | 1.24 |
| D: C + tc_real + brecha_dia | 40 | 12.09 | 13.82 | 16.41 | 1.24 |
| A: completo + historial + candidatas | 45 | 12.35 | 13.97 | 16.78 | 2.16 |

**Set elegido: C**: estructurales + mercado rezagado + régimen (ley, ASPO) + historial del inmueble + otras candidatas; **sin macro y sin mes del año** (38 features).

## 4. Tuning (Optuna, 40 trials sobre las 5 ventanas)
- Rango de MdAPE entre trials: 11.90 a 12.60. Mejor trial: 11.899 (1707 árboles, 108 hojas, lr 0.033). Configuración por defecto: 11.952.
- El objetivo L2 ("regression") supera a Huber y L1.
- **Decisión:** Se usan los hiperparámetros por defecto del proyecto (trial 0 de Optuna, MdAPE 11.952). El mejor trial (11.899) mejora sólo 0.05 pp, una diferencia menor al ruido entre ventanas, usando el doble de árboles y más hojas; se prioriza el modelo más simple.

## Resumen del recorrido
| Paso | MdAPE prom. (%) |
|---|---|
| Heurística $/m² del barrio | 17.80 |
| LightGBM sólo estructural | 15.81 |
| + features temporales | 12.69 |
| + historial y candidatas, sin macro ni mes del año | 11.95 |
| + tuning | 11.90 (no adoptado) |

## 5. Prueba posterior: rezago del alquiler frente a la inflación y el dólar
Hipótesis: el alquiler corre detrás de la inflación, así que medir cuánto se atrasó debería anticipar su recuperación.
Variables (todas al mes anterior): atraso real del barrio y de CABA a 12 y 24 meses, inflación acumulada 6/12/24 meses,
variación del dólar oficial, blue y tipo de cambio real a 12 meses. Mismo backtesting de 5 ventanas.

| Experimento | MdAPE prom. (%) | Peor ventana (%) | Sesgo abs. prom. (%) |
|---|---|---|---|
| **Final (38 features)** | **11.95** | 13.32 | 1.49 |
| + atraso 12m | 12.01 | 13.41 | 2.05 |
| + atraso 12m y 24m | 12.04 | 13.42 | 2.05 |
| + inflación acumulada 6/12/24m | 12.01 | 13.45 | 1.03 |
| + dólar 12m | 12.00 | 13.27 | 1.57 |
| + atraso 12m + inflación acumulada | 11.99 | 13.40 | 2.14 |
| + todo el rezago | 12.01 | 13.40 | 1.97 |
| + todo el rezago + tc_real + brecha | 12.17 | 13.86 | 1.72 |

**Conclusión:** ninguna mejora el error (diferencias de ±0.06 pp, dentro del ruido). El rezago existe (EDA: r = -0.88 con la
inflación interanual; re-publicaciones con caída real de 6-10% antes de la ley), pero ya está capturado por las medianas
recientes del barrio, que son precios que ya reaccionaron a la inflación pasada. La inflación acumulada reduce el sesgo
(1.5% a 1.0%) sin mejorar el MdAPE. Se mantiene el modelo final. Detalle en `atraso*.csv`.
