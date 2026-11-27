"""
04_baseline.py
Modelos baseline evaluados en VALIDACIÓN (sep-dic 2020). El test (ene-abr 2021) no se toca.

  B0  Heurística de mercado: mediana de $/m² del barrio en los 3 meses previos x superficie
      (si falta la superficie: mediana de precio del barrio x ambientes en los 3 meses previos)
  B1  Ridge sobre log(precio) con features estructurales y de ubicación (SIN información temporal)
  B2  Ridge con estructurales + temporales (mercado rezagado, macro, régimen legal)
  B3  LightGBM con los mismos features que B2, hiperparámetros por defecto (primer vistazo)

Uso:  py src/04_baseline.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
REP = ROOT / "reports"
REP.mkdir(exist_ok=True)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diccionario import ESTRUCTURALES, TEMPORALES, CATEGORICAS  # noqa: E402

NUM_ESTR = [c for c in ESTRUCTURALES if c not in CATEGORICAS]
CAT_ESTR = [c for c in ESTRUCTURALES if c in CATEGORICAS]
NUM_TEMP = [c for c in TEMPORALES if c not in CATEGORICAS]
CAT_TEMP = [c for c in TEMPORALES if c in CATEGORICAS]


def metricas(y_true, y_pred):
    e = y_pred - y_true
    ape = np.abs(e) / y_true
    le = np.log(y_pred) - np.log(y_true)
    return {"MAE ($)": np.mean(np.abs(e)), "MdAE ($)": np.median(np.abs(e)),
            "MAPE (%)": ape.mean() * 100, "MdAPE (%)": np.median(ape) * 100,
            "RMSE log": np.sqrt(np.mean(le ** 2)),
            "R2 log": 1 - np.sum(le ** 2) / np.sum((np.log(y_true) - np.log(y_true).mean()) ** 2)}


def ridge(num, cat):
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat),
    ])
    return make_pipeline(pre, Ridge(alpha=1.0))


def main():
    df = pd.read_parquet(PROC / "dataset_modelo.parquet")
    # superficie faltante: se imputa con la mediana por ambientes (calculada en train)
    tr_mask = df["split"] == "train"
    med_sup = df[tr_mask].groupby("ambientes")["log_sup"].median()
    df["log_sup"] = df["log_sup"].fillna(df["ambientes"].map(med_sup)).fillna(df.loc[tr_mask, "log_sup"].median())
    df["mes_del_anio"] = df["mes_del_anio"].astype(str)

    tr, va = df[df["split"] == "train"], df[df["split"] == "val"]
    y_tr, y_va = tr["log_precio"], va["precio_real"]
    resultados, preds = {}, {}

    # B0 heurística
    p0 = np.where(va["sup_faltante"] == 0, np.exp(va["mkt_m2_l3"] + va["log_sup"]),
                  np.exp(va["barrio_amb_precio_l3"].fillna(va["mkt_precio_l3"])))
    preds["B0 heurística $/m² barrio"] = p0

    # B1 / B2 ridge
    b1 = ridge(NUM_ESTR, CAT_ESTR).fit(tr[NUM_ESTR + CAT_ESTR], y_tr)
    preds["B1 Ridge estructural"] = np.exp(b1.predict(va[NUM_ESTR + CAT_ESTR]))
    cols2 = NUM_ESTR + NUM_TEMP + CAT_ESTR + CAT_TEMP
    b2 = ridge(NUM_ESTR + NUM_TEMP, CAT_ESTR + CAT_TEMP).fit(tr[cols2], y_tr)
    preds["B2 Ridge estructural + temporal"] = np.exp(b2.predict(va[cols2]))

    # B3 LightGBM (por defecto)
    X = lambda d: d[NUM_ESTR + NUM_TEMP + CAT_ESTR + CAT_TEMP].astype(
        {c: "category" for c in CAT_ESTR + CAT_TEMP})
    Xtr, Xva = X(tr), X(va)
    Xva = Xva.astype({c: pd.CategoricalDtype(Xtr[c].cat.categories) for c in CAT_ESTR + CAT_TEMP})
    b3 = lgb.LGBMRegressor(random_state=42, verbose=-1).fit(Xtr, y_tr)
    preds["B3 LightGBM estr. + temporal (default)"] = np.exp(b3.predict(Xva))

    for k, p in preds.items():
        resultados[k] = metricas(y_va.to_numpy(), np.asarray(p))
    res = pd.DataFrame(resultados).T
    res.to_csv(REP / "baseline_resultados.csv")
    pd.set_option("display.width", 200)
    print(f"Train: {len(tr):,} avisos ({tr.mes.min()} a {tr.mes.max()}) | "
          f"Validación: {len(va):,} avisos ({va.mes.min()} a {va.mes.max()})\n")
    print(res.round({"MAE ($)": 0, "MdAE ($)": 0, "MAPE (%)": 1, "MdAPE (%)": 1, "RMSE log": 3, "R2 log": 3}).to_string())

    # error por mes de validación
    va = va.assign(**{k: v for k, v in preds.items()})
    por_mes = va.groupby("mes").apply(
        lambda g: pd.Series({k: np.median(np.abs(g[k] - g["precio_real"]) / g["precio_real"]) * 100
                             for k in preds}), include_groups=False)
    print("\nMdAPE (%) por mes de validación:\n", por_mes.round(1).to_string())

    # importancia (ganancia) LightGBM
    imp = pd.Series(b3.booster_.feature_importance("gain"), index=Xtr.columns).sort_values(ascending=False)
    print("\nTop 15 features LightGBM (ganancia relativa %):\n",
          (imp / imp.sum() * 100).head(15).round(1).to_string())


def backtest(df: pd.DataFrame) -> pd.DataFrame:
    """Evalúa los modelos en 3 ventanas temporales distintas (todas anteriores al test).
    Muestra si el aporte de las features temporales depende de la ventana elegida."""
    ventanas = [("2019-06", "2019-07", "2019-12"), ("2019-12", "2020-01", "2020-06"),
                ("2020-08", "2020-09", "2020-12")]
    cols2 = NUM_ESTR + NUM_TEMP + CAT_ESTR + CAT_TEMP
    filas = []
    for tr_hasta, va_desde, va_hasta in ventanas:
        tr = df[df["mes"] <= tr_hasta].copy()
        va = df[(df["mes"] >= va_desde) & (df["mes"] <= va_hasta)].copy()
        med = tr.groupby("ambientes")["log_sup"].median()
        for d in (tr, va):
            d["log_sup"] = d["log_sup"].fillna(d["ambientes"].map(med)).fillna(tr["log_sup"].median())

        def lgbm(cols, cats):
            Xtr = tr[cols].astype({c: "category" for c in cats})
            Xva = va[cols].astype({c: pd.CategoricalDtype(Xtr[c].cat.categories) for c in cats})
            return lgb.LGBMRegressor(random_state=42, verbose=-1).fit(Xtr, tr["log_precio"]).predict(Xva)

        pred = {
            "B1 Ridge estructural": ridge(NUM_ESTR, CAT_ESTR).fit(tr[NUM_ESTR + CAT_ESTR], tr["log_precio"])
                                    .predict(va[NUM_ESTR + CAT_ESTR]),
            "B2 Ridge estr. + temporal": ridge(NUM_ESTR + NUM_TEMP, CAT_ESTR + CAT_TEMP)
                                         .fit(tr[cols2], tr["log_precio"]).predict(va[cols2]),
            "LightGBM estructural": lgbm(NUM_ESTR + CAT_ESTR, CAT_ESTR),
            "B3 LightGBM estr. + temporal": lgbm(cols2, CAT_ESTR + CAT_TEMP),
        }
        for k, p in pred.items():
            ape = np.abs(np.exp(p) - va["precio_real"]) / va["precio_real"]
            filas.append({"ventana_val": f"{va_desde} a {va_hasta}", "modelo": k,
                          "MdAPE (%)": np.median(ape) * 100,
                          "sesgo (%)": np.mean(p - va["log_precio"]) * 100})
    return pd.DataFrame(filas)


if __name__ == "__main__":
    main()
    d = pd.read_parquet(PROC / "dataset_modelo.parquet")
    d["mes_del_anio"] = d["mes_del_anio"].astype(str)
    bt = backtest(d)
    bt.to_csv(REP / "baseline_backtest.csv", index=False)
    print("\nBacktesting en 3 ventanas (sesgo > 0 = sobreestima):")
    print(bt.pivot(index="modelo", columns="ventana_val", values=["MdAPE (%)", "sesgo (%)"]).round(1).to_string())
