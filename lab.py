"""Laboratorio de modelos: ¿un modelo de aprendizaje automático ordena las acciones mejor que el azar?
Motor principal: Microsoft Qlib (variables Alpha158 + LightGBM). Si Qlib no se puede instalar o falla,
usa un motor alternativo (scikit-learn) con variables parecidas, y lo informa en lab_resultados.json.
Mide con datos que el modelo no vio (el último 20% del tiempo). No opera ni recomienda.
Salida: lab_resultados.json."""
import json, os, re, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import screener_yahoo as S

H = int(S.P.get("lab_horizonte_dias", 5))      # días hacia adelante que el modelo intenta anticipar
K = int(S.P.get("lab_top_k", 10))              # cuántas acciones forman la "canasta" del ranking
ANIOS = int(S.P.get("lab_anios", 8))
FEATS = ["ret5", "ret20", "ret60", "ret120", "vol20", "vol60", "volrel", "dsma20", "dsma50", "dsma200",
         "dd252", "rng252", "rsi14"]

def limpiar(t):
    return re.sub(r"[^A-Z0-9]", "_", t.upper())

def descargar(lista):
    datos = {}
    for i in range(0, len(lista), 20):
        lote = lista[i:i + 20]
        try:
            d = S.bajar([m["Yahoo"] for m in lote], f"{ANIOS}y")
        except Exception as e:
            print("lab: descarga", e)
            continue
        for m in lote:
            x = d.get(m["Yahoo"])
            if x is None or x.empty or "Close" not in x:
                continue
            x = x.dropna(subset=["Close"]).copy()
            x.index = pd.to_datetime(x.index).tz_localize(None) if getattr(x.index, "tz", None) else pd.to_datetime(x.index)
            if len(x) > 500:
                datos[limpiar(m["Yahoo"])] = x
    return datos

def panel_caracteristicas(datos):
    filas = []
    for t, x in datos.items():
        c, v = x["Close"].astype(float), x["Volume"].astype(float)
        r1 = c.pct_change()
        mx, mn = c.rolling(252).max(), c.rolling(252).min()
        up, dn = r1.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(), (-r1.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        f = pd.DataFrame({"ret5": c.pct_change(5), "ret20": c.pct_change(20), "ret60": c.pct_change(60),
                          "ret120": c.pct_change(120), "vol20": r1.rolling(20).std(), "vol60": r1.rolling(60).std(),
                          "volrel": v / v.rolling(20).mean(), "dsma20": c / c.rolling(20).mean() - 1,
                          "dsma50": c / c.rolling(50).mean() - 1, "dsma200": c / c.rolling(200).mean() - 1,
                          "dd252": c / mx - 1, "rng252": (c - mn) / (mx - mn), "rsi14": 100 - 100 / (1 + up / dn),
                          "fwd": c.shift(-H) / c - 1})
        f["inst"] = t
        filas.append(f.replace([np.inf, -np.inf], np.nan))
    p = pd.concat(filas)
    p.index.name = "date"
    return p.reset_index().set_index(["date", "inst"]).sort_index()

def cortes(panel):
    fechas = sorted(panel.index.get_level_values(0).unique())
    i_test = int(len(fechas) * 0.8)
    return fechas, i_test

def motor_sklearn(panel):
    from sklearn.ensemble import HistGradientBoostingRegressor
    fechas, i_test = cortes(panel)
    X = panel[FEATS].groupby(level=0).rank(pct=True)               # cada día, posición relativa entre las acciones
    y = panel["fwd"].groupby(level=0).rank(pct=True)
    tr = X.index.get_level_values(0) <= fechas[i_test - H - 1]     # hueco de H días para no mezclar futuro
    ok = tr & y.notna().values
    m = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=200, random_state=0)
    m.fit(X[ok], y[ok])
    te = X.index.get_level_values(0) >= fechas[i_test]
    return pd.Series(m.predict(X[te]), index=X.index[te], name="pred")

def motor_qlib(datos, panel):
    import qlib
    from qlib.constant import REG_US
    from qlib.contrib.data.handler import Alpha158
    from qlib.contrib.model.gbdt import LGBModel
    from qlib.data.dataset import DatasetH
    base = Path("lab_qlib")
    csvdir, qdir = base / "csv", base / "datos"
    csvdir.mkdir(parents=True, exist_ok=True)
    for t, x in datos.items():
        d = x[["Open", "High", "Low", "Close", "Volume"]].astype(float)
        d.columns = ["open", "high", "low", "close", "volume"]
        d["factor"], d["symbol"] = 1.0, t
        d.index.name = "date"
        d.to_csv(csvdir / f"{t}.csv")
    subprocess.run([sys.executable, "qlib_src/scripts/dump_bin.py", "dump_all", "--data_path", str(csvdir),
                    "--qlib_dir", str(qdir), "--freq", "day", "--date_field_name", "date",
                    "--symbol_field_name", "symbol", "--include_fields", "open,high,low,close,volume,factor"], check=True)
    # MLflow nuevo ya no admite el almacén de archivos (./mlruns): se fuerza una base SQLite, aislada en lab_qlib/
    uri = "sqlite:///" + str((base / "mlflow.db").resolve())
    os.environ["MLFLOW_TRACKING_URI"] = uri
    try:
        import mlflow
        mlflow.set_tracking_uri(uri)
    except Exception as e:
        print("lab: no pude fijar MLflow directamente:", e)
    qlib.init(provider_uri=str(qdir), region=REG_US,
              exp_manager={"class": "MLflowExpManager", "module_path": "qlib.workflow.expm",
                           "kwargs": {"uri": uri, "default_exp_name": "Experiment"}})
    fechas, i_test = cortes(panel)
    f = lambda i: str(pd.Timestamp(fechas[i]).date())
    i_val = int(i_test * 0.85)

    class Alpha158H(Alpha158):
        def get_label_config(self):
            return ([f"Ref($close, -{H + 1})/Ref($close, -1) - 1"], ["LABEL0"])

    handler = Alpha158H(instruments=list(datos), start_time=f(0), end_time=f(len(fechas) - 1),
                        fit_start_time=f(0), fit_end_time=f(i_val - H - 1))
    ds = DatasetH(handler, segments={"train": (f(0), f(i_val - H - 1)), "valid": (f(i_val), f(i_test - H - 1)),
                                     "test": (f(i_test), f(len(fechas) - 1))})
    modelo = LGBModel(loss="mse", colsample_bytree=0.8, learning_rate=0.05, subsample=0.8, num_leaves=63, num_threads=4)
    modelo.fit(ds)
    pred = modelo.predict(ds, segment="test")
    pred.index = pred.index.set_names(["date", "inst"])
    return pred.rename("pred")

def evaluar(pred, panel):
    df = pd.DataFrame({"pred": pred}).join(panel["fwd"])
    ic = df.dropna().groupby(level=0).apply(lambda g: g["pred"].corr(g["fwd"], method="spearman")).dropna()
    fechas = list(df.dropna().index.get_level_values(0).unique())[::H]           # periodos sin solaparse
    top, uni = [], []
    for d in fechas:
        g = df.xs(d, level=0).dropna()
        if len(g) >= K:
            top.append(g.nlargest(K, "pred")["fwd"].mean())
            uni.append(g["fwd"].mean())
    top, uni = np.array(top), np.array(uni)
    return {"periodo_prueba": [str(pd.Timestamp(df.index.get_level_values(0).min()).date()),
                               str(pd.Timestamp(df.dropna().index.get_level_values(0).max()).date())],
            "ic_medio": round(float(ic.mean()), 4) if len(ic) else None,
            "icir": round(float(ic.mean() / ic.std()), 2) if len(ic) > 2 and ic.std() else None,
            "canasta": {"periodos": int(len(top)), "retorno_medio_pct": round(float(top.mean() * 100), 2) if len(top) else None,
                        "universo_medio_pct": round(float(uni.mean() * 100), 2) if len(uni) else None,
                        "exceso_pct": round(float((top - uni).mean() * 100), 2) if len(top) else None,
                        "periodos_que_gana_pct": round(float((top > uni).mean() * 100), 1) if len(top) else None}}

def main():
    lista = S.cargar()
    nombres = {limpiar(m["Yahoo"]): m["Símbolo"] for m in lista}
    datos = descargar(lista)
    if len(datos) < 20:
        sys.exit(f"Muy pocos tickers con historia suficiente ({len(datos)}).")
    panel = panel_caracteristicas(datos)
    motor, error, pred = "sklearn (alternativo)", "", None
    try:
        if not Path("qlib_src/scripts/dump_bin.py").exists():
            raise RuntimeError("falta la carpeta qlib_src (clonar microsoft/qlib)")
        pred = motor_qlib(datos, panel)
        motor = "Qlib (Alpha158 + LightGBM)"
    except Exception as e:
        error = f"{type(e).__name__}: {str(e)[:400]}"
        print("Qlib no disponible o falló:", error)
    if pred is None:
        pred = motor_sklearn(panel)
    res = evaluar(pred, panel)
    ultimo = pred.index.get_level_values(0).max()
    rk = pred.xs(ultimo, level=0).sort_values(ascending=False)
    res.update({"fecha": str(pd.Timestamp.today().date()), "motor": motor, "error_qlib": error, "tickers": len(datos),
                "horizonte_dias": H, "tamano_canasta": K, "dato_hasta": str(pd.Timestamp(ultimo).date()),
                "ranking_actual": [{"simbolo": nombres.get(i, i), "puntaje": round(float(v), 4)} for i, v in rk.head(15).items()],
                "nota": "Experimento de investigación con precios históricos de Yahoo: no es una recomendación; "
                        "resultados pasados no garantizan resultados futuros."})
    with open("lab_resultados.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ("motor", "ic_medio", "icir", "canasta")}, ensure_ascii=False))

if __name__ == "__main__":
    main()
