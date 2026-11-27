"""
02_macro.py
1) Arma una tabla macro mensual (dólar oficial y blue, brecha, IPC e inflación).
2) Homogeneiza los precios de los avisos:
     precio_ars       alquiler en pesos corrientes (USD convertidos al oficial del día,
                      el mismo criterio que usa la fuente Zenodo)
     precio_usd_blue  alquiler en dólares al tipo de cambio blue del día
     precio_real      alquiler en pesos constantes de abril 2021 (deflactado por IPC)

Entradas : data/processed/avisos_alquiler_caba.parquet  (de 01_limpieza.py)
           data/raw/macro/bluelytics_evolution.json      (api.bluelytics.com.ar/v2/evolution.json)
           data/raw/macro/ipc_indec.csv                  (datos.gob.ar, serie 148.3_INIVELNAL_DICI_M_26)
Salidas  : data/processed/macro_mensual.parquet
           data/processed/avisos_modelo.parquet          (avisos + precios homogeneizados)

Uso:  py src/02_macro.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "macro"
PROC = ROOT / "data" / "processed"
MES_BASE = pd.Period("2021-04", "M")   # pesos constantes de este mes


def dolar_diario() -> pd.DataFrame:
    b = pd.read_json(RAW / "bluelytics_evolution.json")
    b["date"] = pd.to_datetime(b["date"])
    d = b.pivot_table(index="date", columns="source", values="value_sell", aggfunc="mean")
    d = d.rename(columns={"Oficial": "oficial", "Blue": "blue"})[["oficial", "blue"]]
    # completa fines de semana / feriados con el último dato disponible
    d = d.asfreq("D").ffill()
    return d


def macro_mensual(dol: pd.DataFrame) -> pd.DataFrame:
    m = dol.resample("MS").mean()
    m.index = m.index.to_period("M")
    ipc = pd.read_csv(RAW / "ipc_indec.csv", parse_dates=["indice_tiempo"])
    ipc = ipc.set_index(ipc["indice_tiempo"].dt.to_period("M"))["ipc_nivel_general_nacional"].rename("ipc")
    m = m.join(ipc, how="inner")
    m["brecha"] = m["blue"] / m["oficial"] - 1
    m["inflacion_m"] = m["ipc"].pct_change()
    m["inflacion_3m"] = m["ipc"].pct_change(3)
    m["inflacion_12m"] = m["ipc"].pct_change(12)
    m["var_oficial_m"] = m["oficial"].pct_change()
    m["var_blue_m"] = m["blue"].pct_change()
    m["var_blue_3m"] = m["blue"].pct_change(3)
    m.index.name = "mes"
    return m


def main():
    dol = dolar_diario()
    macro = macro_mensual(dol)
    macro.reset_index().assign(mes=lambda x: x["mes"].astype(str)) \
         .to_parquet(PROC / "macro_mensual.parquet", index=False)

    df = pd.read_parquet(PROC / "avisos_alquiler_caba.parquet")
    dia = df["fecha_pub"].dt.normalize()
    df["tc_oficial"] = dia.map(dol["oficial"]).to_numpy()
    df["tc_blue"] = dia.map(dol["blue"]).to_numpy()

    es_usd = df["moneda"] == "USD"
    df["precio_ars"] = np.where(es_usd, df["precio_original"] * df["tc_oficial"], df["precio_original"])
    df["precio_usd_blue"] = df["precio_ars"] / df["tc_blue"]
    ipc = df["mes"].map(macro["ipc"].rename(index=str))
    df["precio_real"] = df["precio_ars"] * macro.loc[MES_BASE, "ipc"] / ipc
    df = df.drop(columns=["precio_usd"])

    # Plausibilidad en moneda dura: descarta precios de venta cargados como alquiler
    # (p.ej. USD 669.000/mes) y valores irrisorios.
    usd_m2 = df["precio_usd_blue"] / df["sup_total"]
    implausible = (~df["precio_usd_blue"].between(50, 10_000)) | (usd_m2 > 50)
    print(f"Descartados por precio implausible en USD blue: {int(implausible.sum()):,}")
    df = df[~implausible].reset_index(drop=True)
    df.to_parquet(PROC / "avisos_modelo.parquet", index=False)

    print(macro.loc["2017-11":"2021-04"].round(3).to_string())
    print("\nAvisos sin tipo de cambio:", int(df["tc_oficial"].isna().sum()))
    print("Avisos sin IPC:", int(ipc.isna().sum()))
    m2 = df.assign(m2=df["precio_real"] / df["sup_total"]).groupby("mes")["m2"].median()
    print("\nMediana alquiler real por m2 (pesos de abr-2021):\n", m2.round(0).to_string())


if __name__ == "__main__":
    main()
