# Nowcasting de alquileres en CABA (2017–2021)

Examen final — Análisis Predictivo (ITBA).

**Objetivo:** estimar el alquiler mensual de un departamento en CABA *en el momento en que se publica*,
combinando sus características con la evolución reciente del mercado. El período (nov-2017 a abr-2021) incluye
la corrida cambiaria de 2018, el cepo y la brecha cambiaria, el ASPO y la entrada en vigor de la
Ley de Alquileres 27.551 (jul-2020).

**Usos:** tasación automática para inmobiliarias y portales, detección de avisos fuera de mercado y
monitoreo del mercado de alquileres.

## Resultado

| | MdAPE | MAPE | Avisos con error ≤ ±20% |
|---|---|---|---|
| Heurística: $/m² del barrio (3 meses previos) × superficie | 18.1% | 25.6% | — |
| **Modelo final (LightGBM, 38 features)** | **13.1%** | **17.5%** | **69%** |

Test: 9.934 avisos de ene-abr 2021, nunca usados para tomar decisiones. En el backtesting (5 ventanas, may-2019 a dic-2020),
las features temporales bajan el error de 15.8% a 12.7% y el sesgo de 8% a 2% respecto de un modelo sólo estructural.

## Datos

| Fuente | Período | Contenido |
|---|---|---|
| [Zenodo – Mercado inmobiliario en CABA](https://zenodo.org/records/13826379) (CC BY 4.0) | nov-2017 a mar-2020 | Avisos de alquiler con precio, ubicación, superficie, amenities y descripción |
| Properati vía Kaggle ([jluza92](https://www.kaggle.com/datasets/jluza92/argentina-properati-listings-dataset-20202021), [juanmartnrodrguez](https://www.kaggle.com/datasets/juanmartnrodrguez/argentina-dataset-propiedades)) | dic-2019 a abr-2021 | Avisos de Argentina; se filtran departamentos en alquiler en CABA |
| [Bluelytics](https://api.bluelytics.com.ar/v2/evolution.json) | diario | Dólar oficial y blue |
| [INDEC vía datos.gob.ar](https://datos.gob.ar/) (serie `148.3_INIVELNAL_DICI_M_26`) | mensual | IPC nacional |

Dataset final: **141.929 avisos** (133.773 desde feb-2018 para el modelado), 48 barrios y 15 comunas.
Variable respuesta: `log(alquiler en pesos constantes de abr-2021)`. Detalle de cada columna en
[docs/diccionario_variables.md](docs/diccionario_variables.md).

## Cómo replicar

```bash
pip install -r requirements.txt
py src/00_descargar_datos.py        # datos crudos -> data/raw/ (Kaggle requiere token en ~/.kaggle/kaggle.json)
py src/01_limpieza.py               # limpieza y unificación de fuentes
py src/02_macro.py                  # tipo de cambio, IPC y precios homogeneizados
py src/03_features.py               # features temporales y partición train/val/test
py src/06_entrenar_final.py         # entrena y guarda models/modelo_final.joblib
py src/07_predecir_test.py          # predice el test -> reports/test/predicciones_test.csv
```

En Linux/Mac, `python` en lugar de `py`. Los pasos 06 y 07 son deterministas: re-ejecutarlos produce exactamente las mismas predicciones.

Análisis (no necesarios para replicar el modelo):

```bash
py src/04_baseline.py               # baselines y primer backtesting
py src/05_seleccion.py modelos      # comparación de familias de modelos
py src/05_seleccion.py ablaciones   # aporte de cada grupo de features
py src/05_seleccion.py combinaciones  # elige el set final de features
py src/05_seleccion.py atraso       # prueba posterior: rezago frente a inflación y dólar
py src/05_seleccion.py tuning 40    # Optuna (~40 min)
py src/08_evaluacion_test.py        # baselines y error por segmento en test
py src/diccionario.py               # regenera el diccionario de variables
```

## Estructura

```
src/
  00_descargar_datos.py   descarga de datos crudos
  01_limpieza.py          filtros, deduplicación, barrios oficiales, features de texto
  02_macro.py             dólar / IPC, conversión de precios, filtro de plausibilidad
  03_features.py          features de mercado rezagado, régimen, historial del inmueble, partición
  04_baseline.py          baselines (heurística, Ridge, LightGBM)
  05_seleccion.py         backtesting, ablaciones, combinaciones y tuning
  06_entrenar_final.py    ENTREGABLE: entrena y guarda el modelo final
  07_predecir_test.py     ENTREGABLE: aplica el modelo final al test
  08_evaluacion_test.py   análisis del desempeño en test
  diccionario.py          diccionario de variables (fuente única de las listas de features)
  modelado.py             utilidades compartidas (folds, modelos, métricas)
notebooks/01_eda.ipynb    análisis exploratorio
forecasting/              experimento aparte: pronóstico del alquiler por barrio a 1, 3 y 6 meses (ver su README)
presentacion/             presentación interactiva (abrir index.html; flechas para navegar, I = índice)
docs/                     diccionario de variables (.md y .csv)
reports/                  resultados (CSV) y figuras
models/                   modelo final serializado
```

## Decisiones metodológicas clave

- **Sin leakage temporal:** las features de mercado de un aviso del mes *m* usan sólo avisos de meses anteriores;
  las macro, el dato del mes anterior.
- **Partición temporal:** train feb-2018 a ago-2020, validación sep-dic 2020, test ene-abr 2021.
  El modelo final se entrena con train + validación.
- **Selección por backtesting** en 5 ventanas: una sola ventana de validación llevaba a conclusiones equivocadas
  (el nivel de precios de sep-dic 2020 coincidía con el promedio de entrenamiento).
- **Variables descartadas por depender de la fuente** (baños, dormitorios, antigüedad, expensas): permitirían
  al modelo reconocer el período en lugar de aprender el efecto.

## Limitaciones

- Precios de **publicación**, no de contrato, y sin expensas.
- La implementación de la Ley de Alquileres coincide con la reapertura post-ASPO: sus efectos no se pueden separar.
- Avisos publicados en USD: el modelo los sobreestima en test (+12%) porque la brecha bajó en 2021 y el modelo final no usa variables cambiarias.
- Datos hasta abr-2021: no cubren la reforma de 2023 ni el DNU 70/2023. Para producción haría falta scrapear avisos actuales.
