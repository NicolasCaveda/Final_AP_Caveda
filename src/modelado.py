"""
modelado.py
Utilidades compartidas por la selección de modelos y el entrenamiento final:
carga de datos, ventanas de backtesting, preprocesamiento por fold, constructores de modelos y métricas.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diccionario import ESTRUCTURALES, TEMPORALES, CANDIDATAS, CATEGORICAS, TARGET  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
SEED = 42

# Ventanas de backtesting (origen móvil, ventana de entrenamiento expansiva desde feb-2018).
# Todas son anteriores al test (ene-abr 2021), que no se usa para elegir nada.
FOLDS = [
    ("F1", "2019-05", "2019-08"),
    ("F2", "2019-09", "2019-12"),
    ("F3", "2020-01", "2020-04"),
    ("F4", "2020-05", "2020-08"),
    ("F5", "2020-09", "2020-12"),
]

# Grupos de features (para ablaciones)
MACRO = [c for c in TEMPORALES if c.startswith("macro_") or c in ("brecha_dia", "tc_real")]
MERCADO = [c for c in TEMPORALES if c.startswith(("mkt_", "caba_", "oferta_"))]
REGIMEN = ["ley_vigente", "aspo"]
CALENDARIO = ["mes_del_anio"]
HISTORIAL = ["prev_log_precio", "prev_dif_mkt", "meses_desde_prev"]
ATRASO_12M = ["atraso_barrio_12m", "atraso_caba_12m"]
ATRASO_24M = ["atraso_barrio_24m", "atraso_caba_24m"]
INFL_ACUM = ["infl_acum_6m", "infl_acum_12m", "infl_acum_24m"]
DOLAR_12M = ["dolar_oficial_var_12m", "dolar_blue_var_12m", "tc_real_var_12m"]
REZAGO = ATRASO_12M + ATRASO_24M + INFL_ACUM + DOLAR_12M
OTRAS_CAND = [c for c in CANDIDATAS if c not in HISTORIAL + REZAGO]
BASE = ESTRUCTURALES + TEMPORALES


def cargar() -> pd.DataFrame:
    df = pd.read_parquet(PROC / "dataset_modelo.parquet")
    df["mes_del_anio"] = df["mes_del_anio"].astype(str)
    return df


def preparar(tr: pd.DataFrame, te: pd.DataFrame):
    """Imputaciones que usan estadísticos de train (sin mirar el período a predecir)."""
    tr, te = tr.copy(), te.copy()
    med = tr.groupby("ambientes")["log_sup"].median()
    glob = tr["log_sup"].median()
    for d in (tr, te):
        d["log_sup"] = d["log_sup"].fillna(d["ambientes"].map(med)).fillna(glob)
    return tr, te


def a_categorias(tr: pd.DataFrame, te: pd.DataFrame, feats):
    cats = [c for c in feats if c in CATEGORICAS]
    Xtr, Xte = tr[feats].copy(), te[feats].copy()
    for c in cats:                      # categorías como texto (comuna viene como float)
        Xtr[c] = Xtr[c].astype(str).astype("category")
        Xte[c] = Xte[c].astype(str).astype(pd.CategoricalDtype(Xtr[c].cat.categories))
    return Xtr, Xte, cats


# ----------------------------------------------------------------------------
# Modelos: cada constructor devuelve una función fit_predict(tr, te, feats) -> pred en log
# ----------------------------------------------------------------------------
def fp_ridge(alpha=1.0):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    def fp(tr, te, feats):
        num = [c for c in feats if c not in CATEGORICAS]
        cat = [c for c in feats if c in CATEGORICAS]
        pre = ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat)])
        m = make_pipeline(pre, Ridge(alpha=alpha)).fit(tr[feats], tr[TARGET])
        return m.predict(te[feats])
    return fp


def lgbm_params(**kw):
    p = dict(n_estimators=800, learning_rate=0.05, num_leaves=63, min_child_samples=40,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
             random_state=SEED, n_jobs=-1, verbose=-1)
    p.update(kw)
    return p


def fp_lgbm(**kw):
    import lightgbm as lgb

    def fp(tr, te, feats):
        Xtr, Xte, _ = a_categorias(tr, te, feats)
        m = lgb.LGBMRegressor(**lgbm_params(**kw)).fit(Xtr, tr[TARGET])
        return m.predict(Xte)
    return fp


def fp_xgb(**kw):
    import xgboost as xgb
    p = dict(n_estimators=800, learning_rate=0.05, max_depth=8, min_child_weight=5, subsample=0.8,
             colsample_bytree=0.8, tree_method="hist", enable_categorical=True, max_cat_to_onehot=1,
             random_state=SEED, n_jobs=-1)
    p.update(kw)

    def fp(tr, te, feats):
        Xtr, Xte, _ = a_categorias(tr, te, feats)
        return xgb.XGBRegressor(**p).fit(Xtr, tr[TARGET]).predict(Xte)
    return fp


def fp_catboost(**kw):
    from catboost import CatBoostRegressor
    p = dict(iterations=1500, learning_rate=0.08, depth=8, loss_function="RMSE",
             random_seed=SEED, verbose=0, thread_count=-1, allow_writing_files=False)
    p.update(kw)

    def fp(tr, te, feats):
        cats = [c for c in feats if c in CATEGORICAS]
        Xtr, Xte = tr[feats].copy(), te[feats].copy()
        for c in cats:
            Xtr[c], Xte[c] = Xtr[c].astype(str), Xte[c].astype(str)
        return CatBoostRegressor(**p, cat_features=cats).fit(Xtr, tr[TARGET]).predict(Xte)
    return fp


def fp_histgb(**kw):
    from sklearn.ensemble import HistGradientBoostingRegressor
    p = dict(max_iter=800, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=40,
             l2_regularization=1.0, random_state=SEED, categorical_features="from_dtype")
    p.update(kw)

    def fp(tr, te, feats):
        Xtr, Xte, _ = a_categorias(tr, te, feats)
        return HistGradientBoostingRegressor(**p).fit(Xtr, tr[TARGET]).predict(Xte)
    return fp


def fp_heuristica():
    """B0: mediana de $/m² del barrio (3 meses previos) x superficie."""
    def fp(tr, te, feats):
        return np.where(te["sup_faltante"] == 0, te["mkt_m2_l3"] + te["log_sup"],
                        te["barrio_amb_precio_l3"].fillna(te["mkt_precio_l3"]))
    return fp


# ----------------------------------------------------------------------------
# Métricas y backtesting
# ----------------------------------------------------------------------------
def metricas(y_log, p_log) -> dict:
    y, p = np.exp(y_log), np.exp(p_log)
    ape = np.abs(p - y) / y
    e = p_log - y_log
    return {"MdAPE": np.median(ape) * 100, "MAPE": ape.mean() * 100,
            "MAE": np.mean(np.abs(p - y)), "RMSE_log": np.sqrt(np.mean(e ** 2)),
            "sesgo": np.mean(e) * 100}


def backtest(df, fit_predict, feats, folds=FOLDS, detalle=False):
    filas, preds = [], []
    for nombre, desde, hasta in folds:
        tr = df[df["mes"] < desde]
        te = df[(df["mes"] >= desde) & (df["mes"] <= hasta)]
        tr, te = preparar(tr, te)
        p = fit_predict(tr, te, feats)
        filas.append({"fold": nombre, **metricas(te[TARGET].to_numpy(), p)})
        if detalle:
            preds.append(te[["mes", "barrio", "ambientes", "publicado_usd", "prev_log_precio", TARGET]]
                         .assign(pred=p, fold=nombre))
    res = pd.DataFrame(filas)
    return (res, pd.concat(preds)) if detalle else res


def resumir(res: pd.DataFrame) -> dict:
    return {"MdAPE_prom": res["MdAPE"].mean(), "MdAPE_peor": res["MdAPE"].max(),
            "MAPE_prom": res["MAPE"].mean(), "RMSE_log_prom": res["RMSE_log"].mean(),
            "sesgo_abs_prom": res["sesgo"].abs().mean(), "MAE_prom": res["MAE"].mean()}
