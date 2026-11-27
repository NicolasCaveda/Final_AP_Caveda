"""
presentacion/exportar_datos.py
Exporta los agregados que usan los gráficos interactivos de presentacion/index.html.

Lee sólo salidas del proyecto (data/processed, reports/, forecasting/resultados) y escribe
presentacion/datos.js (window.DATOS = {...}). No es parte del pipeline del modelo.

Uso (desde la carpeta del proyecto):  py presentacion/exportar_datos.py
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

RAIZ = Path(__file__).resolve().parent.parent
PROC, REP, FC = RAIZ / "data" / "processed", RAIZ / "reports", RAIZ / "forecasting" / "resultados"
OUT = Path(__file__).resolve().parent / "datos.js"
AMENITIES = ["txt_pileta", "txt_gimnasio", "txt_sum", "txt_parrilla", "txt_balcon", "txt_terraza", "txt_cochera",
             "txt_amoblado", "txt_aire_acond", "txt_lavadero", "txt_seguridad", "txt_a_estrenar", "txt_luminoso"]
NOMBRE_AMEN = {"txt_pileta": "Pileta", "txt_gimnasio": "Gimnasio", "txt_sum": "SUM", "txt_parrilla": "Parrilla",
               "txt_balcon": "Balcón", "txt_terraza": "Terraza", "txt_cochera": "Cochera", "txt_amoblado": "Amoblado",
               "txt_aire_acond": "Aire acond.", "txt_lavadero": "Lavadero", "txt_seguridad": "Seguridad",
               "txt_a_estrenar": "A estrenar", "txt_luminoso": "Luminoso"}
rng = np.random.default_rng(42)


def r(x, k=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), k)


def lista(s, k=4):
    return [r(v, k) for v in s]


def titulo_barrio(b):
    return " ".join(w.capitalize() if w not in ("de", "del") else w for w in str(b).split())


def main():
    a = pd.read_parquet(PROC / "avisos_modelo.parquet")
    a["mes"] = a["mes"].astype(str)
    a["m2"] = a["precio_real"] / a["sup_total"]
    a["amb_cat"] = np.where(a["ambientes"] >= 4, "4+", a["ambientes"].astype("Int64").astype(str))
    mac = pd.read_parquet(PROC / "macro_mensual.parquet")
    mac["mes"] = mac["mes"].astype(str)
    D = {}

    # ---------- Dataset: embudo y fuentes ----------
    log = pd.read_csv(REP / "limpieza_log.csv")
    limpio = len(pd.read_parquet(PROC / "avisos_alquiler_caba.parquet", columns=["mes"]))
    pasos = [(p, int(n)) for p, n in zip(log["paso"], log["filas_descartadas"]) if n > 0]
    pasos.append(("precio_implausible", limpio - len(a)))
    D["embudo"] = {"inicial": limpio + int(log["filas_descartadas"].sum()), "pasos": pasos, "final": len(a)}
    D["fuentes"] = a.groupby("fuente").agg(n=("mes", "size"), desde=("mes", "min"), hasta=("mes", "max")) \
        .reset_index().to_dict("records")
    D["n_barrios"] = int(a["barrio"].nunique())

    # ---------- Evolución mensual ----------
    con_sup = a[a["sup_total"].notna()]
    ev = pd.DataFrame({
        "m2": con_sup[con_sup["moneda"] == "ARS"].groupby("mes")["m2"].median(),
        "n": a.groupby("mes").size(),
        "usd": a.groupby("mes")["moneda"].apply(lambda s: (s == "USD").mean() * 100),
        "fuente": a.groupby("mes")["fuente"].agg(lambda s: s.mode()[0]),
    }).reset_index()
    ev = ev.merge(mac[["mes", "inflacion_12m", "brecha", "oficial", "blue"]], on="mes", how="left")
    D["evolucion"] = {
        "mes": ev["mes"].tolist(), "m2": lista(ev["m2"], 1), "n": ev["n"].astype(int).tolist(),
        "usd": lista(ev["usd"], 1), "fuente": ev["fuente"].tolist(),
        "infl12": lista(ev["inflacion_12m"] * 100, 1), "brecha": lista(ev["brecha"] * 100, 1),
    }
    D["eventos"] = [
        {"mes": "2018-05", "txt": "Corrida cambiaria"}, {"mes": "2019-08", "txt": "PASO"},
        {"mes": "2019-10", "txt": "Cepo"}, {"mes": "2020-03", "txt": "ASPO"},
        {"mes": "2020-07", "txt": "Ley 27.551"}, {"mes": "2021-01", "txt": "Test"},
    ]
    corr = ev.dropna(subset=["m2", "inflacion_12m"])
    D["corr_infl"] = r(np.corrcoef(corr["m2"], corr["inflacion_12m"])[0, 1], 2)

    # ---------- Índice por ambientes (base: promedio 2018) ----------
    idx = {}
    for amb in ["1", "2", "3", "4+"]:
        s = con_sup[(con_sup["moneda"] == "ARS") & (con_sup["amb_cat"].astype(str) == amb)].groupby("mes")["m2"].median()
        s = s.rolling(3, min_periods=1).mean()
        base = s[s.index.str.startswith("2018")].mean()
        idx[amb] = lista(s.reindex(ev["mes"]) / base * 100, 1)
    D["indice_amb"] = idx

    # ---------- Re-publicaciones: cambio real vs. la publicación anterior ----------
    dm = pd.read_parquet(PROC / "dataset_modelo.parquet",
                         columns=["mes", "log_precio", "prev_log_precio", "meses_desde_prev", "split", "barrio",
                                  "lat", "lon", "log_m2", "log_sup", "ambientes", "publicado_usd", "comuna"] + AMENITIES)
    dm["mes"] = dm["mes"].astype(str)
    rp = dm[dm["prev_log_precio"].notna() & dm["meses_desde_prev"].between(1, 12)].copy()
    rp["cambio"] = (np.exp(rp["log_precio"] - rp["prev_log_precio"]) - 1) * 100
    g = rp.groupby("mes")["cambio"].agg(["median", "size"])
    g = g[g["size"] >= 30]
    D["republicaciones"] = {"mes": g.index.tolist(), "cambio": lista(g["median"], 2), "n": g["size"].astype(int).tolist(),
                            "share": r(dm["prev_log_precio"].notna().mean() * 100, 1)}

    # ---------- Mapa: muestra de avisos con $/m² ----------
    mp = dm[dm["mes"] >= "2020-01"].dropna(subset=["lat", "lon", "log_m2"])
    mp = mp.sample(min(5000, len(mp)), random_state=1)
    D["mapa"] = {"lat": lista(mp["lat"], 4), "lon": lista(mp["lon"], 4), "m2": lista(np.exp(mp["log_m2"]), 0)}

    # Ranking de barrios ($/m² real, avisos en pesos, 2020-2021)
    rb = con_sup[(con_sup["moneda"] == "ARS") & (con_sup["mes"] >= "2020-01")].groupby("barrio")["m2"] \
        .agg(["median", "size"])
    rb = rb[rb["size"] >= 100].sort_values("median", ascending=False)
    D["barrios_m2"] = [{"barrio": titulo_barrio(b), "m2": r(v, 0), "n": int(n)} for b, (v, n) in rb.iterrows()]

    # ---------- Superficie vs. precio (muestra) ----------
    sp = con_sup[(con_sup["mes"] >= "2020-01")].sample(3000, random_state=2)
    D["sup_precio"] = {"sup": lista(sp["sup_total"], 0), "precio": lista(sp["precio_real"], 0),
                       "usd": (sp["moneda"] == "USD").astype(int).tolist()}
    D["rho_sup"] = r(con_sup[["sup_total", "precio_real"]].corr("spearman").iloc[0, 1], 2)

    # ---------- Prima de amenities (diferencia de medianas de $/m², mismo nº de ambientes) ----------
    pa = []
    base = dm[dm["publicado_usd"] == 0]
    for c in AMENITIES:
        difs, pesos = [], []
        for amb, gg in base.groupby("ambientes"):
            con, sin = gg[gg[c] == 1]["log_m2"], gg[gg[c] == 0]["log_m2"]
            if len(con) >= 50 and len(sin) >= 50:
                difs.append(con.median() - sin.median()); pesos.append(len(gg))
        pa.append({"amenity": NOMBRE_AMEN[c], "prima": r((np.exp(np.average(difs, weights=pesos)) - 1) * 100, 1),
                   "share": r(base[c].mean() * 100, 1)})
    D["amenities"] = sorted(pa, key=lambda x: -x["prima"])

    # ---------- Prima USD vs. brecha ----------
    pu = con_sup.groupby(["mes", "moneda"])["m2"].median().unstack()
    pu = (pu["USD"] / pu["ARS"]).rename("prima").reset_index().merge(mac[["mes", "brecha"]], on="mes")
    D["usd_prima"] = {"mes": pu["mes"].tolist(), "prima": lista(pu["prima"], 3), "brecha": lista(pu["brecha"] * 100, 1)}

    # ---------- Split ----------
    D["split"] = dm.groupby("split")["mes"].agg(["min", "max", "size"]).reset_index() \
        .rename(columns={"size": "n"}).to_dict("records")

    # ---------- Modelado ----------
    def por_fold(csv):
        t = pd.read_csv(csv)
        return {e: {"MdAPE": lista(g["MdAPE"], 2), "sesgo": lista(g["sesgo"], 2)} for e, g in t.groupby("experimento")}
    D["modelos_fold"] = por_fold(REP / "seleccion" / "modelos_por_fold.csv")
    D["ablaciones_fold"] = por_fold(REP / "seleccion" / "ablaciones_por_fold.csv")
    D["combinaciones_fold"] = por_fold(REP / "seleccion" / "combinaciones_por_fold.csv")
    D["atraso"] = pd.read_csv(REP / "seleccion" / "atraso.csv").round(3).to_dict("records")
    D["ablaciones"] = pd.read_csv(REP / "seleccion" / "ablaciones.csv").round(3).to_dict("records")
    D["modelos"] = pd.read_csv(REP / "seleccion" / "modelos.csv").round(3).to_dict("records")
    tr = pd.read_csv(REP / "seleccion" / "tuning_trials.csv")
    D["tuning"] = tr[["number", "value", "params_n_estimators", "params_num_leaves", "params_learning_rate", "params_objective"]].round(4).to_dict("records")

    # ---------- Test ----------
    D["test_baselines"] = pd.read_csv(REP / "test" / "comparacion_baselines_test.csv", index_col=0) \
        .round(3).reset_index().rename(columns={"index": "modelo"}).to_dict("records")
    D["test_segmentos"] = pd.read_csv(REP / "test" / "error_por_segmento_test.csv").round(3).to_dict("records")
    imp = pd.read_csv(REP / "test" / "importancia_features.csv", index_col=0)["ganancia_%"]
    D["importancia"] = [{"feature": k, "ganancia": r(v, 2)} for k, v in imp.items()]
    D["test_metricas"] = pd.read_csv(REP / "test" / "metricas_test.csv", index_col=0)["valor"].round(3).to_dict()
    pt = pd.read_csv(REP / "test" / "predicciones_test.csv")
    print("columnas predicciones_test:", list(pt.columns))
    col_real = next(c for c in pt.columns if c in ("precio_real", "real", "y_real"))
    col_pred = "pred_precio_real"
    ps = pt.sample(2500, random_state=3)
    D["test_scatter"] = {"real": lista(ps[col_real], 0), "pred": lista(ps[col_pred], 0)}
    err = (pt[col_pred] / pt[col_real] - 1) * 100
    D["test_error_hist"] = np.histogram(err.clip(-60, 60), bins=np.arange(-60, 62.5, 5))[0].tolist()

    # ---------- Forecasting (anexo) ----------
    D["fc_periodo"] = pd.read_csv(FC / "backtest_mae_por_periodo.csv", header=[0, 1], index_col=0).round(2) \
        .reset_index().to_json(orient="split", force_ascii=False)
    D["fc_test"] = pd.read_csv(FC / "test_resumen.csv").round(2).to_dict("records")

    # ---------- Tasador demo: regresión log-lineal sobre sep-dic 2020 ----------
    # Simplificación del modelo final para el navegador: barrio + superficie + ambientes + amenities + moneda.
    tz = dm[dm["mes"].between("2020-09", "2020-12")].dropna(subset=["log_sup"]).copy()
    te = dm[dm["split"] == "test"].dropna(subset=["log_sup"]).copy()
    feats = ["log_sup", "publicado_usd"] + AMENITIES
    barrios = sorted(tz["barrio"].value_counts()[lambda s: s >= 30].index)
    def X(df):
        x = df[feats].astype(float).copy()
        amb = df["ambientes"].clip(1, 5).fillna(2)
        for k in (2, 3, 4, 5):
            x[f"amb_{k}"] = (amb == k).astype(float)
        for b in barrios[1:]:
            x[f"b_{b}"] = (df["barrio"] == b).astype(float)
        return x
    m = Ridge(alpha=1.0).fit(X(tz), tz["log_precio"])
    te_ok = te[te["barrio"].isin(barrios)]
    mdape = (np.abs(np.exp(m.predict(X(te_ok)) - te_ok["log_precio"]) - 1)).median() * 100
    coef = dict(zip(X(tz).columns, m.coef_))
    D["tasador"] = {
        "intercepto": r(m.intercept_, 5),
        "log_sup": r(coef["log_sup"], 5), "usd": r(coef["publicado_usd"], 5),
        "amb": {str(k): r(coef[f"amb_{k}"], 5) for k in (2, 3, 4, 5)},
        "amenities": {NOMBRE_AMEN[c]: r(coef[c], 5) for c in AMENITIES},
        "barrios": {titulo_barrio(b): r(0.0 if i == 0 else coef[f"b_{b}"], 5) for i, b in enumerate(barrios)},
        "mdape_test": r(mdape, 1), "n_train": int(len(tz)),
    }
    print(f"Tasador demo: MdAPE test {mdape:.1f}% con {len(tz):,} avisos de entrenamiento")

    OUT.write_text("window.DATOS = " + json.dumps(D, ensure_ascii=False, separators=(",", ":")) + ";\n",
                   encoding="utf-8")
    print(f"{OUT.name}: {OUT.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
