"""
diccionario.py
Diccionario de variables: fuente única de verdad sobre qué es cada columna y qué rol cumple.
Los scripts de modelado importan de acá las listas de features.

Roles:
  target        variable respuesta
  estructural   feature de la propiedad / ubicación (no depende del momento)
  temporal      feature de contexto temporal (mercado rezagado, macro, régimen)
  candidata     feature a evaluar en la selección de modelos (no entra al baseline)
  auxiliar      se usa para construir otras variables, evaluar o filtrar; no entra al modelo
  descartada    existe en los datos pero no se usa (con el motivo)

Uso:  py src/diccionario.py   -> genera docs/diccionario_variables.md y .csv
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# (variable, rol, tipo, origen, descripción, disponible al predecir, observaciones)
VARIABLES = [
    # ---------------- identificación y tiempo ----------------
    ("fuente", "auxiliar", "categórica", "limpieza", "Fuente del aviso: 'zenodo' (nov-17 a dic-19) o 'properati' (ene-20 a abr-21).", "sí", "No se usa como feature: identifica el período."),
    ("id_aviso", "auxiliar", "texto", "fuente", "Identificador del aviso en la fuente original.", "sí", "No es único entre re-publicaciones."),
    ("fecha_pub", "auxiliar", "fecha", "fuente", "Fecha de publicación del aviso.", "sí", ""),
    ("mes", "auxiliar", "periodo (AAAA-MM)", "derivada", "Mes de publicación. Define la partición y las ventanas de los lags.", "sí", ""),
    ("split", "auxiliar", "categórica", "derivada", "Partición temporal: train (feb-18 a ago-20), val (sep-20 a dic-20), test (ene-21 a abr-21).", "—", ""),
    # ---------------- target y precios ----------------
    ("precio_real", "auxiliar", "numérica ($)", "derivada", "Alquiler mensual en pesos constantes de abril 2021 (precio_ars deflactado por IPC nacional).", "—", "Escala en la que se reportan las métricas (MAE, MAPE)."),
    ("log_precio", "target", "numérica", "derivada", "log(precio_real). Variable respuesta del modelo.", "—", "Se modela en log por la asimetría (skew 4.9 -> 1.5)."),
    ("precio_original", "auxiliar", "numérica", "fuente", "Precio publicado, en la moneda del aviso.", "sí", ""),
    ("moneda", "auxiliar", "categórica", "fuente", "Moneda de publicación (ARS / USD).", "sí", "Se usa vía publicado_usd."),
    ("precio_ars", "auxiliar", "numérica ($)", "derivada", "Alquiler en pesos corrientes. Avisos en USD convertidos al dólar oficial del día (mismo criterio que la fuente Zenodo).", "sí", ""),
    ("precio_usd_blue", "auxiliar", "numérica (USD)", "derivada", "Alquiler en dólares al tipo de cambio blue del día.", "sí", "Usado para el filtro de plausibilidad."),
    ("log_m2", "auxiliar", "numérica", "derivada", "log(precio_real / sup_total). Base de las features de mercado.", "—", "Usarla como feature sería leakage."),
    # ---------------- estructurales: propiedad ----------------
    ("log_sup", "estructural", "numérica", "fuente + texto", "log de la superficie total (m²). Si falta en la fuente se extrae del texto; si sigue faltando se imputa con la mediana por ambientes de train.", "sí", "Principal determinante del precio (rho 0.84)."),
    ("sup_faltante", "estructural", "binaria", "derivada", "1 si la superficie no estaba ni en la fuente ni en el texto (valor imputado).", "sí", "Mucho más frecuente en Properati: vigilar que no actúe como proxy del período."),
    ("sup_de_texto", "candidata", "binaria", "derivada", "1 si la superficie se extrajo de la descripción (75% coincide ±10% con la declarada).", "sí", ""),
    ("ambientes", "estructural", "numérica", "fuente + texto", "Cantidad de ambientes (1-8). Faltantes completados desde el texto ('2 ambientes', 'monoambiente'; 95% de acuerdo).", "sí", ""),
    ("ratio_cubierta", "candidata", "numérica", "derivada", "Superficie cubierta / total.", "sí", "39% faltante en Properati."),
    ("publicado_usd", "estructural", "binaria", "derivada", "1 si el aviso se publicó en dólares.", "sí", "Señal de segmento alto (~2x $/m²). Su efecto en pesos reales depende del tipo de cambio -> ver tc_real."),
    ("largo_desc_pct", "estructural", "numérica (0-1)", "derivada", "Largo de la descripción como percentil dentro de su fuente.", "sí", "Reemplaza a largo_desc, cuyo nivel depende de la fuente."),
    ("txt_pileta", "estructural", "binaria", "texto", "Menciona pileta/piscina.", "sí", "Prima +38% en $/m²."),
    ("txt_gimnasio", "estructural", "binaria", "texto", "Menciona gimnasio.", "sí", "Prima +62% en $/m²."),
    ("txt_sum", "estructural", "binaria", "texto", "Menciona SUM / salón de usos múltiples.", "sí", ""),
    ("txt_parrilla", "estructural", "binaria", "texto", "Menciona parrilla o quincho.", "sí", ""),
    ("txt_balcon", "estructural", "binaria", "texto", "Menciona balcón.", "sí", ""),
    ("txt_terraza", "estructural", "binaria", "texto", "Menciona terraza.", "sí", ""),
    ("txt_cochera", "estructural", "binaria", "texto", "Menciona cochera/garage.", "sí", ""),
    ("txt_amoblado", "estructural", "binaria", "texto", "Menciona amoblado/amueblado.", "sí", ""),
    ("txt_aire_acond", "estructural", "binaria", "texto", "Menciona aire acondicionado / split.", "sí", ""),
    ("txt_lavadero", "estructural", "binaria", "texto", "Menciona lavadero/laundry.", "sí", ""),
    ("txt_seguridad", "estructural", "binaria", "texto", "Menciona seguridad, vigilancia, portería o encargado.", "sí", ""),
    ("txt_a_estrenar", "estructural", "binaria", "texto", "Menciona 'a estrenar'.", "sí", ""),
    ("txt_apto_prof", "estructural", "binaria", "texto", "Menciona 'apto profesional'.", "sí", ""),
    ("txt_luminoso", "estructural", "binaria", "texto", "Menciona luminoso / mucha luz.", "sí", ""),
    # ---------------- estructurales: ubicación ----------------
    ("barrio", "estructural", "categórica (48)", "fuente, normalizada", "Barrio oficial de CABA (los barrios comerciales de los avisos se mapean a los 48 oficiales).", "sí", ""),
    ("comuna", "estructural", "categórica (15)", "derivada", "Comuna correspondiente al barrio.", "sí", ""),
    ("lat", "estructural", "numérica", "fuente", "Latitud. Si falta, centroide (mediana) del barrio.", "sí", ""),
    ("lon", "estructural", "numérica", "fuente", "Longitud. Si falta, centroide (mediana) del barrio.", "sí", ""),
    ("latlon_imputada", "candidata", "binaria", "derivada", "1 si las coordenadas se imputaron con el centroide del barrio.", "sí", "Sólo ocurre en Properati (7.5%)."),
    # ---------------- temporales: mercado rezagado ----------------
    ("mkt_m2_l3", "temporal", "numérica", "derivada", "Mediana de log($/m² real) del barrio en los 3 meses previos (si hay <15 avisos: comuna; si no: CABA).", "sí", "Nivel de precios reciente de la zona."),
    ("mkt_tend_3m", "temporal", "numérica", "derivada", "Tendencia del barrio: mkt_m2 de [m-3, m-1] menos el de [m-6, m-4] (variación % aprox.).", "sí", ""),
    ("mkt_rel_caba", "temporal", "numérica", "derivada", "Prima del barrio sobre CABA: mkt_m2_l3 - caba_m2_l3.", "sí", ""),
    ("caba_m2_l3", "temporal", "numérica", "derivada", "Mediana de log($/m² real) de toda CABA en los 3 meses previos.", "sí", "Nivel general del mercado."),
    ("caba_tend_3m", "temporal", "numérica", "derivada", "Tendencia de CABA a 3 meses (misma definición que mkt_tend_3m).", "sí", ""),
    ("oferta_share_barrio", "temporal", "numérica", "derivada", "Participación del barrio en los avisos de CABA en los 3 meses previos.", "sí", "Reemplaza conteos absolutos, que dependen de la cobertura de cada fuente."),
    ("oferta_var_caba", "temporal", "numérica", "derivada", "log(avisos de CABA en m-1) - log(promedio mensual de m-3 a m-1): aceleración de la oferta.", "sí", ""),
    ("mkt_m2_l1", "descartada", "numérica", "derivada", "Como mkt_m2_l3 pero sólo el mes anterior.", "sí", "Redundante con mkt_m2_l3 (r = 0.99) y más ruidosa."),
    ("caba_m2_l1", "descartada", "numérica", "derivada", "Como caba_m2_l3 pero sólo el mes anterior.", "sí", "Redundante con caba_m2_l3 (r = 0.96)."),
    ("caba_n_l1", "descartada", "numérica", "derivada", "Cantidad de avisos en CABA el mes anterior.", "sí", "Nivel depende de la cobertura de la fuente; reemplazada por oferta_var_caba."),
    ("barrio_n_l1", "descartada", "numérica", "derivada", "Cantidad de avisos del barrio el mes anterior.", "sí", "Idem; reemplazada por oferta_share_barrio."),
    ("barrio_amb_precio_l3", "auxiliar", "numérica", "derivada", "Mediana de log_precio del barrio x ambientes en los 3 meses previos.", "sí", "Sólo para el baseline heurístico B0."),
    ("mkt_precio_l3", "auxiliar", "numérica", "derivada", "Mediana de log_precio del barrio en los 3 meses previos.", "sí", "Respaldo del baseline B0 y base de prev_dif_mkt."),
    # ---------------- temporales: macro ----------------
    ("macro_inflacion_m_l1", "temporal", "numérica", "INDEC", "Inflación mensual (IPC nacional) del mes anterior.", "sí", ""),
    ("macro_inflacion_3m_l1", "temporal", "numérica", "INDEC", "Inflación acumulada de 3 meses, al mes anterior.", "sí", ""),
    ("macro_inflacion_12m_l1", "temporal", "numérica", "INDEC", "Inflación interanual al mes anterior.", "sí", "r = -0.88 con el nivel real de alquileres; drift alto (casi un indicador del período) -> evaluar en ablación."),
    ("macro_var_blue_3m_l1", "temporal", "numérica", "Bluelytics", "Variación del dólar blue en los 3 meses previos.", "sí", ""),
    ("brecha_dia", "temporal", "numérica", "Bluelytics", "Brecha cambiaria del día de publicación: blue / oficial - 1.", "sí", "Reemplaza a macro_brecha_l1 (r = 0.96)."),
    ("tc_real", "temporal", "numérica", "Bluelytics + INDEC", "log(dólar oficial del día) - log(IPC del mes anterior): tipo de cambio real.", "sí", "Explica cómo varía en pesos reales el precio de los avisos en USD."),
    ("macro_brecha_l1", "descartada", "numérica", "Bluelytics", "Brecha promedio del mes anterior.", "sí", "Redundante con brecha_dia."),
    # ---------------- temporales: régimen y calendario ----------------
    ("ley_vigente", "temporal", "binaria", "derivada", "1 si el aviso es posterior al 1-jul-2020 (Ley de Alquileres 27.551).", "sí", "En train sólo hay 2 meses con ley (jul-ago 2020)."),
    ("aspo", "temporal", "binaria", "derivada", "1 si se publicó durante el ASPO en AMBA (20-mar-2020 a 8-nov-2020).", "sí", ""),
    ("mes_del_anio", "temporal", "categórica (1-12)", "derivada", "Mes calendario (estacionalidad de mudanzas).", "sí", "Con ~3 años de datos, se confunde con eventos puntuales."),
    # ---------------- candidatas: historial del inmueble ----------------
    ("prev_log_precio", "candidata", "numérica", "derivada", "Último log_precio publicado para el mismo inmueble (barrio, ambientes, superficie y coordenadas) en un mes anterior.", "sí", "~20% de los avisos de val/test son re-publicaciones de inmuebles vistos antes."),
    ("prev_dif_mkt", "candidata", "numérica", "derivada", "prev_log_precio - mkt_precio_l3: qué tan caro estaba el inmueble respecto de su barrio.", "sí", ""),
    ("meses_desde_prev", "candidata", "numérica", "derivada", "Meses desde la publicación anterior del mismo inmueble.", "sí", ""),
    # ---------------- candidatas: rezago del alquiler frente a la inflación y el dólar ----------------
    ("atraso_barrio_12m", "candidata", "numérica", "derivada", "Caída del $/m² real del barrio entre el mismo trimestre de hace 12 meses y los últimos 3 meses (= inflación acumulada - aumento nominal). Positivo: alquileres atrasados.", "sí", "Disponible desde feb-2019 (requiere 15 meses de historia)."),
    ("atraso_caba_12m", "candidata", "numérica", "derivada", "Idem para toda CABA.", "sí", "Disponible desde feb-2019."),
    ("atraso_barrio_24m", "candidata", "numérica", "derivada", "Idem a 24 meses (duración de los contratos pre-ley).", "sí", "Disponible desde feb-2020."),
    ("atraso_caba_24m", "candidata", "numérica", "derivada", "Idem a 24 meses para toda CABA.", "sí", "Disponible desde feb-2020."),
    ("infl_acum_6m", "candidata", "numérica", "INDEC", "Inflación acumulada 6 meses al mes anterior (log).", "sí", ""),
    ("infl_acum_12m", "candidata", "numérica", "INDEC", "Inflación acumulada 12 meses al mes anterior (log).", "sí", "Mismo dato que macro_inflacion_12m_l1, en log."),
    ("infl_acum_24m", "candidata", "numérica", "INDEC", "Inflación acumulada 24 meses al mes anterior (log).", "sí", "Disponible desde ene-2019."),
    ("dolar_oficial_var_12m", "candidata", "numérica", "Bluelytics", "Variación del dólar oficial en 12 meses al mes anterior (log).", "sí", ""),
    ("dolar_blue_var_12m", "candidata", "numérica", "Bluelytics", "Variación del dólar blue en 12 meses al mes anterior (log).", "sí", ""),
    ("tc_real_var_12m", "candidata", "numérica", "Bluelytics + INDEC", "Variación del tipo de cambio real oficial en 12 meses al mes anterior (log).", "sí", ""),
    # ---------------- descartadas por depender de la fuente ----------------
    ("dormitorios", "descartada", "numérica", "Properati", "Cantidad de dormitorios.", "sí", "100% faltante en Zenodo: actuaría como indicador del período."),
    ("banos", "descartada", "numérica", "Properati", "Cantidad de baños.", "sí", "100% faltante en Zenodo."),
    ("antiguedad", "descartada", "numérica", "Zenodo + texto", "Antigüedad del edificio (años).", "sí", "90% faltante en Properati."),
    ("expensas", "descartada", "numérica", "Zenodo + texto", "Expensas mensuales ($ corrientes).", "sí", "78% faltante en Properati."),
    ("zen_ascensor", "descartada", "binaria", "Zenodo", "Tiene ascensor (columna propia de Zenodo).", "sí", "No existe en Properati."),
    ("zen_frente", "descartada", "binaria", "Zenodo", "Departamento al frente.", "sí", "No existe en Properati."),
    ("zen_contrafrente", "descartada", "binaria", "Zenodo", "Departamento al contrafrente.", "sí", "No existe en Properati."),
    ("largo_desc", "descartada", "numérica", "derivada", "Cantidad de caracteres de la descripción.", "sí", "Nivel depende de la fuente (Properati 928 vs Zenodo 656); se usa largo_desc_pct."),
    ("titulo", "auxiliar", "texto", "fuente", "Título del aviso (sólo Properati).", "sí", "Insumo de las features txt_*."),
    ("descripcion", "auxiliar", "texto", "fuente", "Descripción del aviso.", "sí", "Insumo de las features txt_*."),
]

DIC = pd.DataFrame(VARIABLES, columns=["variable", "rol", "tipo", "origen", "descripcion",
                                       "disponible_al_predecir", "observaciones"])

ESTRUCTURALES = DIC.query("rol == 'estructural'")["variable"].tolist()
TEMPORALES = DIC.query("rol == 'temporal'")["variable"].tolist()
CANDIDATAS = DIC.query("rol == 'candidata'")["variable"].tolist()
CATEGORICAS = ["barrio", "comuna", "mes_del_anio"]
TARGET = "log_precio"


def generar():
    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    DIC.to_csv(out / "diccionario_variables.csv", index=False, encoding="utf-8-sig")
    titulos = {"target": "Variable respuesta", "estructural": "Features estructurales (propiedad y ubicación)",
               "temporal": "Features temporales (mercado rezagado, macro y régimen)",
               "candidata": "Features candidatas (se evalúan en la selección de modelos)",
               "auxiliar": "Variables auxiliares (no entran al modelo)",
               "descartada": "Variables descartadas"}
    lineas = ["# Diccionario de variables", "",
              "Dataset: `data/processed/dataset_modelo.parquet` — una fila por aviso de alquiler de departamento en CABA.",
              "Generado por `src/diccionario.py` (fuente única de verdad: los scripts de modelado toman de ahí las listas de features).", "",
              "**Regla anti-leakage:** las features de mercado de un aviso del mes *m* usan sólo avisos de meses anteriores; "
              "las macro usan el dato del mes anterior, salvo el tipo de cambio del día.", "",
              "| Rol | Cantidad |", "|---|---|"]
    lineas += [f"| {titulos[r]} | {n} |" for r, n in DIC["rol"].value_counts().reindex(titulos).dropna().astype(int).items()]
    for rol, titulo in titulos.items():
        sub = DIC[DIC["rol"] == rol]
        if sub.empty:
            continue
        lineas += ["", f"## {titulo}", "", "| Variable | Tipo | Origen | Descripción | Observaciones |", "|---|---|---|---|---|"]
        lineas += [f"| `{r.variable}` | {r.tipo} | {r.origen} | {r.descripcion} | {r.observaciones} |" for r in sub.itertuples()]
    (out / "diccionario_variables.md").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(f"Diccionario: {len(DIC)} variables -> docs/diccionario_variables.md y .csv")
    print(DIC["rol"].value_counts().to_string())


if __name__ == "__main__":
    generar()
