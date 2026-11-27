"""
forecasting/01_panel.py
Construye el panel mensual para el experimento de FORECASTING (pronóstico a futuro).

Unidad: zona x mes, donde zona = cada barrio con oferta suficiente + "CABA" (agregado).
Nivel:  mediana del log($/m² real, pesos de abr-2021) de los avisos publicados en pesos con superficie
        conocida. Se excluyen los avisos en USD porque su peso en la oferta varía (6%-17%) y su conversión
        depende del tipo de cambio: meterían ruido de composición en el índice.

MOMENTO DE EMISIÓN DEL PRONÓSTICO (conjunto de información del origen m):
  el pronóstico "desde m" se emite a mitad del mes m+1. En ese momento:
    - ya cerraron los avisos del mes m                -> nivel(m) y toda la historia de avisos hasta m
    - ya se publicó el IPC del mes m (INDEC, ~día 15) -> nivel(m) se puede deflactar; inflación hasta m
    - se conoce el dólar promedio del mes m           -> dólar y brecha hasta m
  Nada de m+1 en adelante entra en las features. El script lo verifica: reconstruye el panel truncando los
  datos en cada origen y compara (ver chequear_sin_futuro()).

Selección de zonas: sólo con meses hasta dic-2020 (los meses objetivo ene-abr 2021 son test, como en el
proyecto principal).

Sólo LEE los archivos del proyecto principal (no modifica nada):
  ../data/processed/avisos_modelo.parquet, ../data/processed/macro_mensual.parquet
Salida: forecasting/data/panel.parquet

Uso (desde la carpeta del proyecto):  py forecasting/01_panel.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
PROC = AQUI.parent / "data" / "processed"
OUT = AQUI / "data"

MIN_MEDIANA_MENSUAL = 25                      # barrios con al menos 25 avisos/mes (mediana)
MIN_N_MES = 10                                # meses con menos avisos quedan como faltantes
FIN_ENTRENAMIENTO = pd.Period("2020-12", "M")  # los meses posteriores son test
LEY = pd.Period("2020-07", "M")


def cargar():
    a = pd.read_parquet(PROC / "avisos_modelo.parquet",
                        columns=["mes", "barrio", "precio_real", "sup_total", "moneda"])
    a = a[(a["moneda"] == "ARS") & a["sup_total"].notna()].copy()
    a["mes"] = pd.PeriodIndex(a["mes"], freq="M")
    a["log_m2"] = np.log(a["precio_real"] / a["sup_total"])
    mac = pd.read_parquet(PROC / "macro_mensual.parquet")
    mac["mes"] = pd.PeriodIndex(mac["mes"], freq="M")
    return a, mac.set_index("mes").sort_index()


def elegir_barrios(a):
    """Barrios con oferta suficiente, mirando sólo meses de entrenamiento (<= dic-2020)."""
    conteo = a[a["mes"] <= FIN_ENTRENAMIENTO].groupby(["barrio", "mes"]).size().unstack()
    return conteo.median(axis=1)[lambda s: s >= MIN_MEDIANA_MENSUAL].index.tolist()


def serie(g: pd.DataFrame) -> pd.DataFrame:
    """Nivel mensual + error estándar muestral de la mediana (bootstrap) = piso de ruido."""
    rng = np.random.default_rng(0)
    filas = []
    for mes, x in g.groupby("mes"):
        v = x["log_m2"].to_numpy()
        boot = np.median(rng.choice(v, size=(200, len(v))), axis=1)
        filas.append({"mes": mes, "nivel": np.median(v), "n": len(v), "se": boot.std()})
    return pd.DataFrame(filas)


def construir(a, mac, barrios, hasta=None):
    """Panel con features del origen m. Si `hasta` se indica, usa sólo datos hasta ese mes (para el chequeo)."""
    if hasta is not None:
        a, mac = a[a["mes"] <= hasta], mac.loc[:hasta]
    partes = [serie(a).assign(zona="CABA")] + [serie(a[a["barrio"] == b]).assign(zona=b) for b in barrios]
    p = pd.concat(partes, ignore_index=True)
    p.loc[p["n"] < MIN_N_MES, ["nivel", "se"]] = np.nan
    meses = pd.period_range(a["mes"].min(), a["mes"].max(), freq="M")
    idx = pd.MultiIndex.from_product([["CABA"] + barrios, meses], names=["zona", "mes"])
    p = p.set_index(["zona", "mes"]).reindex(idx).reset_index().sort_values(["zona", "mes"])

    # Serie propia
    g = p.groupby("zona")["nivel"]
    p["ma3"] = g.transform(lambda s: s.rolling(3, min_periods=2).mean())
    for k in (1, 3, 6, 12):
        p[f"d{k}"] = p["ma3"] - p.groupby("zona")["ma3"].shift(k)       # variación real del nivel suavizado
    p["vol6"] = g.transform(lambda s: s.diff().rolling(6, min_periods=4).std())

    # Contexto de CABA y oferta
    caba = p[p["zona"] == "CABA"].set_index("mes")[["ma3", "d1", "d3", "d6", "d12"]].add_prefix("caba_")
    p = p.join(caba, on="mes")
    p["rel_caba"] = p["ma3"] - p["caba_ma3"]
    oferta = p[p["zona"] == "CABA"].set_index("mes")["n"]
    p["oferta_var"] = p["mes"].map(np.log(oferta) - np.log(oferta.rolling(6, min_periods=3).mean()))
    p["share_oferta"] = p["n"] / p["mes"].map(oferta)

    # Macro, todo hasta el mes m inclusive (se conoce a mitad de m+1)
    lip = np.log(mac["ipc"])
    macro = pd.DataFrame(index=mac.index)
    for k in (1, 3, 6, 12, 24):
        macro[f"infl_{k}m"] = lip.diff(k)
    macro["acel_infl"] = macro["infl_3m"] * 4 - macro["infl_12m"]   # anualizada reciente vs. interanual
    macro["dol_of_3m"] = np.log(mac["oficial"]).diff(3)
    macro["dol_of_12m"] = np.log(mac["oficial"]).diff(12)
    macro["dol_blue_3m"] = np.log(mac["blue"]).diff(3)
    macro["dol_blue_12m"] = np.log(mac["blue"]).diff(12)
    macro["brecha"] = mac["brecha"]
    macro["tc_real"] = np.log(mac["oficial"]) - lip
    p = p.join(macro, on="mes")

    # Régimen (conocido en el origen)
    p["ley_vigente"] = (p["mes"] >= LEY).astype(int)
    p["aspo"] = p["mes"].between(pd.Period("2020-03", "M"), pd.Period("2020-11", "M")).astype(int)
    p["es_caba"] = (p["zona"] == "CABA").astype(int)
    return p


FEATURES = ["nivel", "ma3", "d1", "d3", "d6", "d12", "vol6", "caba_ma3", "caba_d1", "caba_d3", "caba_d6",
            "caba_d12", "rel_caba", "oferta_var", "share_oferta", "infl_1m", "infl_3m", "infl_6m", "infl_12m",
            "infl_24m", "acel_infl", "dol_of_3m", "dol_of_12m", "dol_blue_3m", "dol_blue_12m", "brecha",
            "tc_real", "ley_vigente", "aspo"]


def chequear_sin_futuro(a, mac, barrios, completo, origenes):
    """Para cada origen o, reconstruye el panel con datos SÓLO hasta o y compara las features de la fila o
    con las del panel completo. Si coinciden, ninguna feature usa información de o+1 en adelante."""
    peor = 0.0
    for o in origenes:
        trunco = construir(a, mac, barrios, hasta=o)
        x = completo[completo["mes"] == o].set_index("zona")[FEATURES]
        y = trunco[trunco["mes"] == o].set_index("zona")[FEATURES].loc[x.index]
        dif = (x - y).abs().max().max()
        mismos_nan = (x.isna() == y.isna()).all().all()
        assert mismos_nan and (np.isnan(dif) or dif < 1e-12), f"Feature con información futura en el origen {o}"
        peor = max(peor, 0 if np.isnan(dif) else dif)
    return peor


def main():
    OUT.mkdir(exist_ok=True)
    a, mac = cargar()
    barrios = elegir_barrios(a)
    p = construir(a, mac, barrios)

    origenes = [pd.Period(m, "M") for m in ("2019-05", "2020-03", "2020-06", "2020-10")]
    dif = chequear_sin_futuro(a, mac, barrios, p, origenes)
    print(f"Chequeo sin información futura: OK en {len(origenes)} orígenes (máx. diferencia {dif:.1e})")

    ej = p[(p["zona"] == "palermo") & (p["mes"] == pd.Period("2020-06", "M"))].iloc[0]
    print("Ejemplo palermo, origen 2020-06 (se emite a mitad de jul-2020):",
          {k: round(float(ej[k]), 4) for k in ["nivel", "ma3", "d3", "d12", "infl_3m", "infl_24m", "brecha"]})

    p["mes"] = p["mes"].astype(str)
    p.to_parquet(OUT / "panel.parquet", index=False)
    print(f"Panel: {p['zona'].nunique()} zonas ({len(barrios)} barrios + CABA) x {p['mes'].nunique()} meses "
          f"({p['mes'].min()} a {p['mes'].max()}) = {len(p):,} filas")
    print("Piso de ruido (error estándar mediano de la mediana mensual):",
          p.groupby(p["zona"] == "CABA")["se"].median().rename({True: "CABA", False: "barrios"}).round(4).to_dict())


if __name__ == "__main__":
    main()
