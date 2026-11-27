"""
05_seleccion.py
Selección de modelos con backtesting de origen móvil (5 ventanas de 4 meses, may-2019 a dic-2020).
El test (ene-abr 2021) NO se usa.

Etapas (se pueden correr por separado):
  py src/05_seleccion.py modelos      -> compara familias de modelos con el mismo set de features
  py src/05_seleccion.py ablaciones   -> LightGBM quitando / agregando grupos de features
  py src/05_seleccion.py combinaciones -> combina lo que mejoró y elige el set final de features
  py src/05_seleccion.py atraso       -> prueba variables de rezago frente a inflación y dólar
  py src/05_seleccion.py tuning       -> Optuna sobre LightGBM con el mejor set de features
Resultados en reports/seleccion/.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelado as M  # noqa: E402

OUT = M.ROOT / "reports" / "seleccion"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 220)


def correr(df, experimentos, archivo):
    filas, por_fold = [], []
    for nombre, fp, feats in experimentos:
        t = time.time()
        res = M.backtest(df, fp, feats)
        filas.append({"experimento": nombre, "n_features": len(feats), **M.resumir(res),
                      "segundos": round(time.time() - t)})
        por_fold.append(res.assign(experimento=nombre))
        print(f"  {nombre:<45} MdAPE prom {filas[-1]['MdAPE_prom']:.2f}  peor {filas[-1]['MdAPE_peor']:.2f}"
              f"  |sesgo| {filas[-1]['sesgo_abs_prom']:.2f}  ({filas[-1]['segundos']}s)", flush=True)
    tabla = pd.DataFrame(filas).sort_values("MdAPE_prom")
    folds = pd.concat(por_fold)
    tabla.to_csv(OUT / f"{archivo}.csv", index=False)
    folds.to_csv(OUT / f"{archivo}_por_fold.csv", index=False)
    print("\n", tabla.round(3).to_string(index=False))
    print("\nMdAPE por fold:\n", folds.pivot(index="experimento", columns="fold", values="MdAPE")
          .loc[tabla["experimento"]].round(1).to_string())
    return tabla


def modelos(df):
    f = M.BASE
    exps = [
        ("B0 heurística $/m² barrio", M.fp_heuristica(), f),
        ("Ridge", M.fp_ridge(), f),
        ("HistGradientBoosting", M.fp_histgb(), f),
        ("LightGBM", M.fp_lgbm(), f),
        ("XGBoost", M.fp_xgb(), f),
        ("CatBoost", M.fp_catboost(), f),
    ]
    return correr(df, exps, "modelos")


def ablaciones(df):
    B = M.BASE
    sin = lambda grupo: [c for c in B if c not in grupo]
    fp = M.fp_lgbm()
    exps = [
        ("completo (estructural + temporal)", fp, B),
        ("solo estructural", fp, M.ESTRUCTURALES),
        ("sin mercado rezagado", fp, sin(M.MERCADO)),
        ("sin macro", fp, sin(M.MACRO)),
        ("sin régimen (ley, ASPO)", fp, sin(M.REGIMEN)),
        ("sin mes_del_anio", fp, sin(M.CALENDARIO)),
        ("sin sup_faltante", fp, sin(["sup_faltante"])),
        ("sin publicado_usd", fp, sin(["publicado_usd"])),
        ("sin lat/lon", fp, sin(["lat", "lon"])),
        ("+ historial del inmueble", fp, B + M.HISTORIAL),
        ("+ otras candidatas", fp, B + M.OTRAS_CAND),
        ("+ historial + otras candidatas", fp, B + M.HISTORIAL + M.OTRAS_CAND),
    ]
    tabla = correr(df, exps, "ablaciones")

    # error en inmuebles nuevos vs re-publicados, con y sin historial
    filas = []
    for nombre, feats in [("completo", B), ("+ historial", B + M.HISTORIAL)]:
        _, pr = M.backtest(df, fp, feats, detalle=True)
        for rep, g in pr.groupby(pr["prev_log_precio"].notna()):
            filas.append({"modelo": nombre, "inmueble": "re-publicado" if rep else "nuevo", "n": len(g),
                          **M.metricas(g[M.TARGET].to_numpy(), g["pred"].to_numpy())})
    seg = pd.DataFrame(filas)
    seg.to_csv(OUT / "ablaciones_nuevo_vs_republicado.csv", index=False)
    print("\nInmuebles nuevos vs re-publicados:\n", seg.round(2).to_string(index=False))
    return tabla


def combinaciones(df):
    """Segunda ronda: combina lo que mejoró en las ablaciones y elige el set final de features.
    Regla: menor MdAPE promedio; si dos sets quedan a menos de 0.05 pp, el de menos features."""
    sin = lambda feats, grupo: [c for c in feats if c not in grupo]
    A = M.BASE + M.HISTORIAL + M.OTRAS_CAND
    B = sin(A, M.MACRO)
    C = sin(B, M.CALENDARIO)
    exps = [
        ("A: completo + historial + candidatas", M.fp_lgbm(), A),
        ("B: A sin macro", M.fp_lgbm(), B),
        ("C: B sin mes_del_anio", M.fp_lgbm(), C),
        ("D: C + tc_real + brecha_dia", M.fp_lgbm(), C + ["tc_real", "brecha_dia"]),
        ("E: C sin régimen", M.fp_lgbm(), sin(C, M.REGIMEN)),
        ("F: C sin sup_faltante", M.fp_lgbm(), sin(C, ["sup_faltante"])),
    ]
    tabla = correr(df, exps, "combinaciones")
    feats_por_exp = {n: f for n, _, f in exps}
    t = tabla.sort_values(["MdAPE_prom", "n_features"]).reset_index(drop=True)
    mejor = t.iloc[0]
    empatados = t[t["MdAPE_prom"] <= mejor["MdAPE_prom"] + 0.05].sort_values("n_features")
    elegido = empatados.iloc[0]["experimento"]
    (OUT / "features_elegidas.json").write_text(json.dumps(feats_por_exp[elegido], ensure_ascii=False, indent=1),
                                                encoding="utf-8")
    print(f"\nSet elegido: {elegido} ({len(feats_por_exp[elegido])} features)")
    return tabla


def atraso(df):
    """Hipótesis: el alquiler corre detrás de la inflación y el dólar -> variables de rezago.
    Se parte del set final elegido y se agregan grupos. Se reporta también el error en avisos en USD."""
    final = json.loads((OUT / "features_elegidas.json").read_text(encoding="utf-8"))
    exps = [
        ("final (38 f.)", final),
        ("+ atraso 12m", final + M.ATRASO_12M),
        ("+ atraso 12m y 24m", final + M.ATRASO_12M + M.ATRASO_24M),
        ("+ inflación acumulada 6/12/24m", final + M.INFL_ACUM),
        ("+ dólar 12m", final + M.DOLAR_12M),
        ("+ atraso 12m + inflación acumulada", final + M.ATRASO_12M + M.INFL_ACUM),
        ("+ todo el rezago", final + M.REZAGO),
        ("+ todo el rezago + tc_real + brecha_dia", final + M.REZAGO + ["tc_real", "brecha_dia"]),
    ]
    filas, por_fold, seg = [], [], []
    for nombre, feats in exps:
        res, pr = M.backtest(df, M.fp_lgbm(), feats, detalle=True)
        filas.append({"experimento": nombre, "n_features": len(feats), **M.resumir(res)})
        por_fold.append(res.assign(experimento=nombre))
        for usd, g in pr.groupby("publicado_usd"):
            seg.append({"experimento": nombre, "moneda": "USD" if usd else "ARS", "n": len(g),
                        **M.metricas(g[M.TARGET].to_numpy(), g["pred"].to_numpy())})
        print(f"  {nombre:<42} MdAPE prom {filas[-1]['MdAPE_prom']:.2f}  peor {filas[-1]['MdAPE_peor']:.2f}"
              f"  |sesgo| {filas[-1]['sesgo_abs_prom']:.2f}", flush=True)
    tabla = pd.DataFrame(filas)
    folds = pd.concat(por_fold)
    seg = pd.DataFrame(seg)
    tabla.to_csv(OUT / "atraso.csv", index=False)
    folds.to_csv(OUT / "atraso_por_fold.csv", index=False)
    seg.to_csv(OUT / "atraso_por_moneda.csv", index=False)
    print("\n", tabla.round(3).to_string(index=False))
    print("\nMdAPE por fold:\n", folds.pivot(index="experimento", columns="fold", values="MdAPE")
          .loc[tabla["experimento"]].round(2).to_string())
    print("\nSesgo por fold (%):\n", folds.pivot(index="experimento", columns="fold", values="sesgo")
          .loc[tabla["experimento"]].round(1).to_string())
    print("\nPor moneda de publicación:\n", seg.pivot(index="experimento", columns="moneda",
          values=["MdAPE", "sesgo"]).loc[tabla["experimento"]].round(2).to_string())
    return tabla


def tuning(df, feats, n_trials=40):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objetivo(trial):
        kw = dict(
            n_estimators=trial.suggest_int("n_estimators", 300, 2500, log=True),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 300, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
            objective=trial.suggest_categorical("objective", ["regression", "huber", "regression_l1"]),
        )
        res = M.backtest(df, M.fp_lgbm(**kw), feats)
        r = M.resumir(res)
        trial.set_user_attr("MdAPE_peor", r["MdAPE_peor"])
        trial.set_user_attr("RMSE_log_prom", r["RMSE_log_prom"])
        return r["MdAPE_prom"]

    estudio = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=M.SEED))
    estudio.enqueue_trial({"n_estimators": 800, "learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 40,
                           "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "objective": "regression"})
    t = time.time()
    for i in range(n_trials):
        estudio.optimize(objetivo, n_trials=1)
        tr_ = estudio.trials[-1]
        print(f"  trial {i:>2}  MdAPE {tr_.value:.3f}  (mejor {estudio.best_value:.3f})  {round(time.time() - t)}s",
              flush=True)
    hist = estudio.trials_dataframe()
    hist.to_csv(OUT / "tuning_trials.csv", index=False)
    mejor = {"params": estudio.best_params, "MdAPE_prom": estudio.best_value,
             **estudio.best_trial.user_attrs, "features": feats}
    (OUT / "mejor_config.json").write_text(json.dumps(mejor, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nMejor configuración:", json.dumps(estudio.best_params, indent=2))
    print("MdAPE promedio:", round(estudio.best_value, 3), "| peor fold:", round(mejor["MdAPE_peor"], 3))
    res = M.backtest(df, M.fp_lgbm(**estudio.best_params), feats)
    res.to_csv(OUT / "tuning_mejor_por_fold.csv", index=False)
    print(res.round(2).to_string(index=False))


if __name__ == "__main__":
    etapa = sys.argv[1] if len(sys.argv) > 1 else "modelos"
    df = M.cargar()
    print(f"Backtesting: {len(M.FOLDS)} ventanas {M.FOLDS[0][1]} a {M.FOLDS[-1][2]} | etapa: {etapa}\n")
    if etapa == "modelos":
        modelos(df)
    elif etapa == "ablaciones":
        ablaciones(df)
    elif etapa == "atraso":
        atraso(df)
    elif etapa == "combinaciones":
        combinaciones(df)
    elif etapa == "tuning":
        feats = json.loads((OUT / "features_elegidas.json").read_text(encoding="utf-8"))
        tuning(df, feats, n_trials=int(sys.argv[2]) if len(sys.argv) > 2 else 40)
