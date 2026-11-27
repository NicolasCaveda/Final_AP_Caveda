# Diccionario de variables

Dataset: `data/processed/dataset_modelo.parquet` — una fila por aviso de alquiler de departamento en CABA.
Generado por `src/diccionario.py` (fuente única de verdad: los scripts de modelado toman de ahí las listas de features).

**Regla anti-leakage:** las features de mercado de un aviso del mes *m* usan sólo avisos de meses anteriores; las macro usan el dato del mes anterior, salvo el tipo de cambio del día.

| Rol | Cantidad |
|---|---|
| Variable respuesta | 1 |
| Features estructurales (propiedad y ubicación) | 23 |
| Features temporales (mercado rezagado, macro y régimen) | 16 |
| Features candidatas (se evalúan en la selección de modelos) | 16 |
| Variables auxiliares (no entran al modelo) | 15 |
| Variables descartadas | 13 |

## Variable respuesta

| Variable | Tipo | Origen | Descripción | Observaciones |
|---|---|---|---|---|
| `log_precio` | numérica | derivada | log(precio_real). Variable respuesta del modelo. | Se modela en log por la asimetría (skew 4.9 -> 1.5). |

## Features estructurales (propiedad y ubicación)

| Variable | Tipo | Origen | Descripción | Observaciones |
|---|---|---|---|---|
| `log_sup` | numérica | fuente + texto | log de la superficie total (m²). Si falta en la fuente se extrae del texto; si sigue faltando se imputa con la mediana por ambientes de train. | Principal determinante del precio (rho 0.84). |
| `sup_faltante` | binaria | derivada | 1 si la superficie no estaba ni en la fuente ni en el texto (valor imputado). | Mucho más frecuente en Properati: vigilar que no actúe como proxy del período. |
| `ambientes` | numérica | fuente + texto | Cantidad de ambientes (1-8). Faltantes completados desde el texto ('2 ambientes', 'monoambiente'; 95% de acuerdo). |  |
| `publicado_usd` | binaria | derivada | 1 si el aviso se publicó en dólares. | Señal de segmento alto (~2x $/m²). Su efecto en pesos reales depende del tipo de cambio -> ver tc_real. |
| `largo_desc_pct` | numérica (0-1) | derivada | Largo de la descripción como percentil dentro de su fuente. | Reemplaza a largo_desc, cuyo nivel depende de la fuente. |
| `txt_pileta` | binaria | texto | Menciona pileta/piscina. | Prima +38% en $/m². |
| `txt_gimnasio` | binaria | texto | Menciona gimnasio. | Prima +62% en $/m². |
| `txt_sum` | binaria | texto | Menciona SUM / salón de usos múltiples. |  |
| `txt_parrilla` | binaria | texto | Menciona parrilla o quincho. |  |
| `txt_balcon` | binaria | texto | Menciona balcón. |  |
| `txt_terraza` | binaria | texto | Menciona terraza. |  |
| `txt_cochera` | binaria | texto | Menciona cochera/garage. |  |
| `txt_amoblado` | binaria | texto | Menciona amoblado/amueblado. |  |
| `txt_aire_acond` | binaria | texto | Menciona aire acondicionado / split. |  |
| `txt_lavadero` | binaria | texto | Menciona lavadero/laundry. |  |
| `txt_seguridad` | binaria | texto | Menciona seguridad, vigilancia, portería o encargado. |  |
| `txt_a_estrenar` | binaria | texto | Menciona 'a estrenar'. |  |
| `txt_apto_prof` | binaria | texto | Menciona 'apto profesional'. |  |
| `txt_luminoso` | binaria | texto | Menciona luminoso / mucha luz. |  |
| `barrio` | categórica (48) | fuente, normalizada | Barrio oficial de CABA (los barrios comerciales de los avisos se mapean a los 48 oficiales). |  |
| `comuna` | categórica (15) | derivada | Comuna correspondiente al barrio. |  |
| `lat` | numérica | fuente | Latitud. Si falta, centroide (mediana) del barrio. |  |
| `lon` | numérica | fuente | Longitud. Si falta, centroide (mediana) del barrio. |  |

## Features temporales (mercado rezagado, macro y régimen)

| Variable | Tipo | Origen | Descripción | Observaciones |
|---|---|---|---|---|
| `mkt_m2_l3` | numérica | derivada | Mediana de log($/m² real) del barrio en los 3 meses previos (si hay <15 avisos: comuna; si no: CABA). | Nivel de precios reciente de la zona. |
| `mkt_tend_3m` | numérica | derivada | Tendencia del barrio: mkt_m2 de [m-3, m-1] menos el de [m-6, m-4] (variación % aprox.). |  |
| `mkt_rel_caba` | numérica | derivada | Prima del barrio sobre CABA: mkt_m2_l3 - caba_m2_l3. |  |
| `caba_m2_l3` | numérica | derivada | Mediana de log($/m² real) de toda CABA en los 3 meses previos. | Nivel general del mercado. |
| `caba_tend_3m` | numérica | derivada | Tendencia de CABA a 3 meses (misma definición que mkt_tend_3m). |  |
| `oferta_share_barrio` | numérica | derivada | Participación del barrio en los avisos de CABA en los 3 meses previos. | Reemplaza conteos absolutos, que dependen de la cobertura de cada fuente. |
| `oferta_var_caba` | numérica | derivada | log(avisos de CABA en m-1) - log(promedio mensual de m-3 a m-1): aceleración de la oferta. |  |
| `macro_inflacion_m_l1` | numérica | INDEC | Inflación mensual (IPC nacional) del mes anterior. |  |
| `macro_inflacion_3m_l1` | numérica | INDEC | Inflación acumulada de 3 meses, al mes anterior. |  |
| `macro_inflacion_12m_l1` | numérica | INDEC | Inflación interanual al mes anterior. | r = -0.88 con el nivel real de alquileres; drift alto (casi un indicador del período) -> evaluar en ablación. |
| `macro_var_blue_3m_l1` | numérica | Bluelytics | Variación del dólar blue en los 3 meses previos. |  |
| `brecha_dia` | numérica | Bluelytics | Brecha cambiaria del día de publicación: blue / oficial - 1. | Reemplaza a macro_brecha_l1 (r = 0.96). |
| `tc_real` | numérica | Bluelytics + INDEC | log(dólar oficial del día) - log(IPC del mes anterior): tipo de cambio real. | Explica cómo varía en pesos reales el precio de los avisos en USD. |
| `ley_vigente` | binaria | derivada | 1 si el aviso es posterior al 1-jul-2020 (Ley de Alquileres 27.551). | En train sólo hay 2 meses con ley (jul-ago 2020). |
| `aspo` | binaria | derivada | 1 si se publicó durante el ASPO en AMBA (20-mar-2020 a 8-nov-2020). |  |
| `mes_del_anio` | categórica (1-12) | derivada | Mes calendario (estacionalidad de mudanzas). | Con ~3 años de datos, se confunde con eventos puntuales. |

## Features candidatas (se evalúan en la selección de modelos)

| Variable | Tipo | Origen | Descripción | Observaciones |
|---|---|---|---|---|
| `sup_de_texto` | binaria | derivada | 1 si la superficie se extrajo de la descripción (75% coincide ±10% con la declarada). |  |
| `ratio_cubierta` | numérica | derivada | Superficie cubierta / total. | 39% faltante en Properati. |
| `latlon_imputada` | binaria | derivada | 1 si las coordenadas se imputaron con el centroide del barrio. | Sólo ocurre en Properati (7.5%). |
| `prev_log_precio` | numérica | derivada | Último log_precio publicado para el mismo inmueble (barrio, ambientes, superficie y coordenadas) en un mes anterior. | ~20% de los avisos de val/test son re-publicaciones de inmuebles vistos antes. |
| `prev_dif_mkt` | numérica | derivada | prev_log_precio - mkt_precio_l3: qué tan caro estaba el inmueble respecto de su barrio. |  |
| `meses_desde_prev` | numérica | derivada | Meses desde la publicación anterior del mismo inmueble. |  |
| `atraso_barrio_12m` | numérica | derivada | Caída del $/m² real del barrio entre el mismo trimestre de hace 12 meses y los últimos 3 meses (= inflación acumulada - aumento nominal). Positivo: alquileres atrasados. | Disponible desde feb-2019 (requiere 15 meses de historia). |
| `atraso_caba_12m` | numérica | derivada | Idem para toda CABA. | Disponible desde feb-2019. |
| `atraso_barrio_24m` | numérica | derivada | Idem a 24 meses (duración de los contratos pre-ley). | Disponible desde feb-2020. |
| `atraso_caba_24m` | numérica | derivada | Idem a 24 meses para toda CABA. | Disponible desde feb-2020. |
| `infl_acum_6m` | numérica | INDEC | Inflación acumulada 6 meses al mes anterior (log). |  |
| `infl_acum_12m` | numérica | INDEC | Inflación acumulada 12 meses al mes anterior (log). | Mismo dato que macro_inflacion_12m_l1, en log. |
| `infl_acum_24m` | numérica | INDEC | Inflación acumulada 24 meses al mes anterior (log). | Disponible desde ene-2019. |
| `dolar_oficial_var_12m` | numérica | Bluelytics | Variación del dólar oficial en 12 meses al mes anterior (log). |  |
| `dolar_blue_var_12m` | numérica | Bluelytics | Variación del dólar blue en 12 meses al mes anterior (log). |  |
| `tc_real_var_12m` | numérica | Bluelytics + INDEC | Variación del tipo de cambio real oficial en 12 meses al mes anterior (log). |  |

## Variables auxiliares (no entran al modelo)

| Variable | Tipo | Origen | Descripción | Observaciones |
|---|---|---|---|---|
| `fuente` | categórica | limpieza | Fuente del aviso: 'zenodo' (nov-17 a dic-19) o 'properati' (ene-20 a abr-21). | No se usa como feature: identifica el período. |
| `id_aviso` | texto | fuente | Identificador del aviso en la fuente original. | No es único entre re-publicaciones. |
| `fecha_pub` | fecha | fuente | Fecha de publicación del aviso. |  |
| `mes` | periodo (AAAA-MM) | derivada | Mes de publicación. Define la partición y las ventanas de los lags. |  |
| `split` | categórica | derivada | Partición temporal: train (feb-18 a ago-20), val (sep-20 a dic-20), test (ene-21 a abr-21). |  |
| `precio_real` | numérica ($) | derivada | Alquiler mensual en pesos constantes de abril 2021 (precio_ars deflactado por IPC nacional). | Escala en la que se reportan las métricas (MAE, MAPE). |
| `precio_original` | numérica | fuente | Precio publicado, en la moneda del aviso. |  |
| `moneda` | categórica | fuente | Moneda de publicación (ARS / USD). | Se usa vía publicado_usd. |
| `precio_ars` | numérica ($) | derivada | Alquiler en pesos corrientes. Avisos en USD convertidos al dólar oficial del día (mismo criterio que la fuente Zenodo). |  |
| `precio_usd_blue` | numérica (USD) | derivada | Alquiler en dólares al tipo de cambio blue del día. | Usado para el filtro de plausibilidad. |
| `log_m2` | numérica | derivada | log(precio_real / sup_total). Base de las features de mercado. | Usarla como feature sería leakage. |
| `barrio_amb_precio_l3` | numérica | derivada | Mediana de log_precio del barrio x ambientes en los 3 meses previos. | Sólo para el baseline heurístico B0. |
| `mkt_precio_l3` | numérica | derivada | Mediana de log_precio del barrio en los 3 meses previos. | Respaldo del baseline B0 y base de prev_dif_mkt. |
| `titulo` | texto | fuente | Título del aviso (sólo Properati). | Insumo de las features txt_*. |
| `descripcion` | texto | fuente | Descripción del aviso. | Insumo de las features txt_*. |

## Variables descartadas

| Variable | Tipo | Origen | Descripción | Observaciones |
|---|---|---|---|---|
| `mkt_m2_l1` | numérica | derivada | Como mkt_m2_l3 pero sólo el mes anterior. | Redundante con mkt_m2_l3 (r = 0.99) y más ruidosa. |
| `caba_m2_l1` | numérica | derivada | Como caba_m2_l3 pero sólo el mes anterior. | Redundante con caba_m2_l3 (r = 0.96). |
| `caba_n_l1` | numérica | derivada | Cantidad de avisos en CABA el mes anterior. | Nivel depende de la cobertura de la fuente; reemplazada por oferta_var_caba. |
| `barrio_n_l1` | numérica | derivada | Cantidad de avisos del barrio el mes anterior. | Idem; reemplazada por oferta_share_barrio. |
| `macro_brecha_l1` | numérica | Bluelytics | Brecha promedio del mes anterior. | Redundante con brecha_dia. |
| `dormitorios` | numérica | Properati | Cantidad de dormitorios. | 100% faltante en Zenodo: actuaría como indicador del período. |
| `banos` | numérica | Properati | Cantidad de baños. | 100% faltante en Zenodo. |
| `antiguedad` | numérica | Zenodo + texto | Antigüedad del edificio (años). | 90% faltante en Properati. |
| `expensas` | numérica | Zenodo + texto | Expensas mensuales ($ corrientes). | 78% faltante en Properati. |
| `zen_ascensor` | binaria | Zenodo | Tiene ascensor (columna propia de Zenodo). | No existe en Properati. |
| `zen_frente` | binaria | Zenodo | Departamento al frente. | No existe en Properati. |
| `zen_contrafrente` | binaria | Zenodo | Departamento al contrafrente. | No existe en Properati. |
| `largo_desc` | numérica | derivada | Cantidad de caracteres de la descripción. | Nivel depende de la fuente (Properati 928 vs Zenodo 656); se usa largo_desc_pct. |
