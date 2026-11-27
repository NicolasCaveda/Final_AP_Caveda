"""
03_features.py
Construye las features del modelo y la partición temporal.

Regla anti-leakage: toda feature de "mercado" para un aviso publicado en el mes m
se calcula SOLO con avisos de meses anteriores (m-1, m-2, ...). Las variables macro
se toman del mes anterior (el IPC del mes m se publica recién a mitad de m+1), salvo
el tipo de cambio del día, que se conoce en tiempo real.

Las features que entran a cada modelo y su descripción están en src/diccionario.py.

Entrada : data/processed/avisos_modelo.parquet, data/processed/macro_mensual.parquet
Salida  : data/processed/dataset_modelo.parquet

Uso:  py src/03_features.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

LEY = pd.Timestamp("2020-07-01")                                   # entrada en vigor Ley 27.551
ASPO = (pd.Timestamp("2020-03-20"), pd.Timestamp("2020-11-08"))    # ASPO en AMBA
MIN_N = 15                       # mínimo de avisos (3 meses) para usar la mediana del barrio

# Partición temporal
INICIO = pd.Period("2018-02", "M")     # los 3 primeros meses no tienen historia para los lags
VAL_DESDE = pd.Period("2020-09", "M")
TEST_DESDE = pd.Period("2021-01", "M")


def lags_por_grupo(base: pd.DataFrame, nivel: str) -> pd.DataFrame:
    """Para cada grupo (barrio/comuna/caba) y mes m: estadísticos de los meses [m-1], [m-3, m-1]
    y [m-6, m-4]. Se usa el promedio de medianas mensuales ponderado por cantidad de avisos."""
    claves = ["mes"] if nivel == "caba" else [nivel, "mes"]
    agg = base.groupby(claves).agg(med_m2=("log_m2", "median"), n=("log_m2", "size"),
                                   med_precio=("log_precio", "median")).reset_index()
    meses = pd.period_range(agg["mes"].min(), agg["mes"].max() + 1, freq="M")
    grupos = [None] if nivel == "caba" else agg[nivel].unique()
    out = []
    for gval in grupos:
        a = agg if gval is None else agg[agg[nivel] == gval]
        a = a.set_index("mes").reindex(meses)
        w = a["n"].fillna(0)

        def ventana(col, desde, hasta):
            num = (a[col] * w).fillna(0).shift(desde).rolling(hasta - desde + 1).sum()
            den = w.shift(desde).rolling(hasta - desde + 1).sum()
            return num / den.replace(0, np.nan), den

        m1, n1 = ventana("med_m2", 1, 1)
        m3, n3 = ventana("med_m2", 1, 3)
        m6, _ = ventana("med_m2", 4, 6)
        m12, _ = ventana("med_m2", 13, 15)     # mismo trimestre, un año antes
        m24, _ = ventana("med_m2", 25, 27)     # mismo trimestre, dos años antes
        p3, _ = ventana("med_precio", 1, 3)
        r = pd.DataFrame({"mes": meses, "m2_l1": m1.values, "m2_l3": m3.values,
                          "m2_l4_6": m6.values, "m2_l13_15": m12.values, "m2_l25_27": m24.values,
                          "precio_l3": p3.values,
                          "n_l1": n1.fillna(0).values, "n_l3": n3.fillna(0).values})
        r["tend_3m"] = r["m2_l3"] - r["m2_l4_6"]              # diferencia en log ~ variación %
        if gval is not None:
            r[nivel] = gval
        out.append(r)
    return pd.concat(out, ignore_index=True)


def historial_inmueble(df: pd.DataFrame) -> pd.DataFrame:
    """Re-publicaciones del mismo inmueble (mismo barrio, ambientes, superficie y coordenadas).
    Para cada aviso, el último precio real publicado del mismo inmueble en un MES ANTERIOR."""
    k = ["barrio", "ambientes", "sup_total", "lat4", "lon4"]
    d = df.assign(lat4=df["lat"].round(4), lon4=df["lon"].round(4))
    ok = d[k].notna().all(axis=1) & (d["latlon_imputada"] == 0)
    d = d[ok].sort_values("fecha_pub")
    # último precio de cada inmueble por mes, y se desplaza al mes siguiente en adelante
    ult = d.groupby(k + ["mes"], dropna=False).agg(p=("log_precio", "last"), f=("fecha_pub", "last")).reset_index()
    ult = ult.sort_values(k + ["mes"])
    ult["prev_log_precio"] = ult.groupby(k)["p"].shift(1)
    ult["prev_fecha"] = ult.groupby(k)["f"].shift(1)
    d = d.merge(ult[k + ["mes", "prev_log_precio", "prev_fecha"]], on=k + ["mes"], how="left")
    d["meses_desde_prev"] = (d["fecha_pub"] - d["prev_fecha"]).dt.days / 30.4
    return d.set_index("row_id")[["prev_log_precio", "meses_desde_prev"]]


def main():
    df = pd.read_parquet(PROC / "avisos_modelo.parquet")
    macro = pd.read_parquet(PROC / "macro_mensual.parquet")
    df["row_id"] = np.arange(len(df))
    df["mes"] = pd.PeriodIndex(df["mes"], freq="M")
    df["log_precio"] = np.log(df["precio_real"])
    df["log_m2"] = np.log(df["precio_real"] / df["sup_total"])      # NaN si falta superficie
    df["amb_cat"] = df["ambientes"].clip(upper=4)

    # ---------------- ubicación: coordenadas faltantes -> centroide del barrio ----------------
    df["latlon_imputada"] = df["lat"].isna().astype(int)
    for c in ["lat", "lon"]:
        df[c] = df[c].fillna(df.groupby("barrio")[c].transform("median"))

    # ---------------- features de mercado (sólo meses anteriores) ----------------
    base = df.dropna(subset=["log_m2"])
    for nivel in ["barrio", "comuna", "caba"]:
        lg = lags_por_grupo(base, nivel)
        lg = lg.rename(columns={c: f"{nivel}_{c}" for c in lg.columns if c not in ("mes", nivel)})
        df = df.merge(lg, on=["mes"] if nivel == "caba" else [nivel, "mes"], how="left")

    # barrio con pocos avisos -> valor de la comuna -> valor de CABA
    for k in ["m2_l1", "m2_l3", "m2_l4_6", "m2_l13_15", "m2_l25_27", "precio_l3", "tend_3m"]:
        poco = df["barrio_n_l3"] < MIN_N
        df[f"mkt_{k}"] = np.where(poco, df[f"comuna_{k}"], df[f"barrio_{k}"])
        df[f"mkt_{k}"] = df[f"mkt_{k}"].fillna(df[f"caba_{k}"])
    df["mkt_rel_caba"] = df["mkt_m2_l3"] - df["caba_m2_l3"]           # prima del barrio vs CABA

    # Atraso del alquiler frente a la inflación: cuánto cayó el $/m² REAL del barrio entre el mismo
    # trimestre de hace 12 (24) meses y los últimos 3 meses. Equivale a inflación acumulada menos el
    # aumento nominal del alquiler en ese lapso. Positivo = los alquileres quedaron atrás.
    for h, lag in [("12m", "m2_l13_15"), ("24m", "m2_l25_27")]:
        df[f"atraso_barrio_{h}"] = df[f"mkt_{lag}"] - df["mkt_m2_l3"]
        df[f"atraso_caba_{h}"] = df[f"caba_{lag}"] - df["caba_m2_l3"]

    # oferta: en términos relativos (los niveles absolutos dependen de la cobertura de cada fuente)
    df["oferta_share_barrio"] = df["barrio_n_l3"] / df["caba_n_l3"]
    df["oferta_var_caba"] = np.log(df["caba_n_l1"]) - np.log(df["caba_n_l3"] / 3)

    # mediana por barrio x ambientes (precio total, 3 meses previos) -> baseline heurístico
    ba = df.groupby(["barrio", "amb_cat", "mes"])["log_precio"].median().rename("x").reset_index()
    ba = pd.concat([ba.assign(mes=ba["mes"] + lag) for lag in (1, 2, 3)])
    ba = ba.groupby(["barrio", "amb_cat", "mes"])["x"].median().rename("barrio_amb_precio_l3").reset_index()
    df = df.merge(ba, on=["barrio", "amb_cat", "mes"], how="left")

    # ---------------- macro (mes anterior) + tipo de cambio del día ----------------
    macro_full = macro.assign(mes=pd.PeriodIndex(macro["mes"], freq="M"))   # sin desplazar
    macro["mes"] = pd.PeriodIndex(macro["mes"], freq="M") + 1
    mcols = ["inflacion_m", "inflacion_3m", "inflacion_12m", "brecha", "var_blue_3m", "ipc"]
    df = df.merge(macro[["mes"] + mcols].rename(columns={c: f"macro_{c}_l1" for c in mcols}),
                  on="mes", how="left")
    df["brecha_dia"] = df["tc_blue"] / df["tc_oficial"] - 1
    # tipo de cambio real: cuántos "pesos de poder adquisitivo constante" vale un dólar oficial.
    # Determina el valor en pesos reales de los avisos publicados en USD.
    df["tc_real"] = np.log(df["tc_oficial"]) - np.log(df["macro_ipc_l1"])

    # Inflación y dólar acumulados en horizontes largos (al mes anterior), en log.
    # Los contratos duraban 2 años (pre-ley) y se ajustan anualmente desde jul-2020.
    m = macro.set_index("mes").sort_index()          # ya desplazado: el valor del mes m es el de m-1
    acum = pd.DataFrame(index=m.index)
    for h in (6, 12, 24):
        acum[f"infl_acum_{h}m"] = np.log(m["ipc"] / m["ipc"].shift(h))
    oficial = macro_full.set_index("mes")["oficial"]
    blue = macro_full.set_index("mes")["blue"]
    acum["dolar_oficial_var_12m"] = np.log(oficial / oficial.shift(12)).reindex(acum.index - 1).to_numpy()
    acum["dolar_blue_var_12m"] = np.log(blue / blue.shift(12)).reindex(acum.index - 1).to_numpy()
    tcr = np.log(oficial) - np.log(macro_full.set_index("mes")["ipc"])
    acum["tc_real_var_12m"] = (tcr - tcr.shift(12)).reindex(acum.index - 1).to_numpy()
    df = df.merge(acum.reset_index(), on="mes", how="left")

    # ---------------- régimen y calendario ----------------
    df["ley_vigente"] = (df["fecha_pub"] >= LEY).astype(int)
    df["aspo"] = df["fecha_pub"].between(*ASPO).astype(int)
    df["mes_del_anio"] = df["fecha_pub"].dt.month

    # ---------------- estructurales ----------------
    df["log_sup"] = np.log(df["sup_total"])
    df["sup_faltante"] = df["sup_total"].isna().astype(int)
    df["publicado_usd"] = (df["moneda"] == "USD").astype(int)
    df["ratio_cubierta"] = df["sup_cubierta"] / df["sup_total"]
    # largo de la descripción como percentil dentro de su fuente (las fuentes truncan distinto)
    df["largo_desc_pct"] = df.groupby("fuente")["largo_desc"].rank(pct=True)

    # ---------------- historial del inmueble (re-publicaciones) ----------------
    hist = historial_inmueble(df)
    df = df.join(hist, on="row_id")
    df["prev_dif_mkt"] = df["prev_log_precio"] - df["mkt_precio_l3"]

    # ---------------- partición ----------------
    df = df[df["mes"] >= INICIO].copy()
    df["split"] = np.select([df["mes"] >= TEST_DESDE, df["mes"] >= VAL_DESDE], ["test", "val"], "train")
    df["mes"] = df["mes"].astype(str)
    df = df.drop(columns=["row_id"])
    df.to_parquet(PROC / "dataset_modelo.parquet", index=False)

    print(f"Dataset de modelado: {len(df):,} filas x {df.shape[1]} columnas")
    print(df.groupby("split").agg(desde=("mes", "min"), hasta=("mes", "max"), filas=("mes", "size"),
                                  pct_inmueble_repetido=("prev_log_precio", lambda s: s.notna().mean() * 100)).round(1))


if __name__ == "__main__":
    main()
