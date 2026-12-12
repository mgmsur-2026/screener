"""Backtest dedicado al volumen de compra: ¿una vela alcista con volumen X veces mayor al promedio de 20 ruedas
anticipa una suba en las 5, 10 y 20 ruedas siguientes? Prueba varios umbrales (2x a 8x) y contextos (país, tendencia,
distancia al máximo de 52 semanas). Es rápido (sin el motor completo): evalúa TODAS las ruedas.
Entrada realista: apertura de la rueda siguiente a la señal (el volumen se conoce recién al cierre).
El exceso se mide contra el promedio de la misma semana Y del mismo país (las argentinas están en pesos, con inflación).
Salida: backtest_volumen.json. Es un análisis de datos: resultados pasados no garantizan resultados futuros."""
import json, math, time
import numpy as np
import pandas as pd
import screener_yahoo as S

UMBRALES = (1.5, 2, 3, 4, 6, 8)
ENFRIA = 10
ANIOS = int(S.P.get("bt_anios", 8))
HORIZ = (5, 10, 20)

def eventos_especie(df, meta):
    """Devuelve (base, eventos): una fila por rueda analizada (base) y una por rueda con pico de compra (por umbral)."""
    o, h, l, c, v = (df[k].astype(float).values for k in ("Open", "High", "Low", "Close", "Volume"))
    n = len(c)
    if n < 300:
        return [], []
    v20 = pd.Series(v).rolling(20).mean().shift(1).values
    sma200 = pd.Series(c).rolling(200).mean().values
    mx252 = pd.Series(h).rolling(252, min_periods=120).max().values
    pais = meta.get("País", "USA")
    fechas = pd.to_datetime(df.index)
    base, ev, ult = [], [], {}
    for i in range(210, n - 22):
        entrada = o[i + 1]
        if not entrada or entrada <= 0:
            continue
        fila = {f"ret{k}": c[i + k] / entrada - 1 for k in HORIZ}
        fila.update({"Fecha": fechas[i], "pais": pais})
        base.append(fila)
        if not (v20[i] and c[i] > o[i] and v[i] > 0):
            continue
        x = v[i] / v20[i]
        dd = c[i] / mx252[i] - 1 if mx252[i] else np.nan
        ctx = {"sma200": "sobre SMA200" if c[i] > sma200[i] else "bajo SMA200",
               "caida": "cerca de máximos (<10% de caída)" if dd > -0.10 else "caída de 10% a 30%" if dd > -0.30 else "caída de más de 30%"}
        for u in UMBRALES:
            if x >= u and i - ult.get(u, -999) >= ENFRIA:
                ult[u] = i
                ev.append({"umbral": u, "Símbolo": meta["Símbolo"], **fila, **ctx})
    return base, ev

def tstat(s):
    return round(float(s.mean() / (s.std() / np.sqrt(len(s)))), 2) if len(s) >= 8 and s.std() else None

def resumen_grupo(g, bs):
    """Estadísticas de un grupo de eventos contra la base semanal por país."""
    if len(g) < 30:
        return {"eventos": int(len(g)), "lectura": "muestra insuficiente (menos de 30 eventos)"}
    g = g.merge(bs, on=["pais", "sem"], how="left")
    ex = g["ret20"] - g["bs"]
    ps = ex.groupby(g["sem"]).mean()
    t = tstat(ps)
    anios = {str(a): round(float(x.mean() * 100), 1) for a, x in ex.groupby(g["Fecha"].dt.year)}
    return {"eventos": int(len(g)), "especies": int(g["Símbolo"].nunique()), "semanas": int(len(ps)),
            "ret5_pct": round(float(g["ret5"].mean() * 100), 2), "ret10_pct": round(float(g["ret10"].mean() * 100), 2),
            "ret20_pct": round(float(g["ret20"].mean() * 100), 2), "ret20_mediana_pct": round(float(g["ret20"].median() * 100), 2),
            "positivos20_pct": round(float((g["ret20"] > 0).mean() * 100), 1),
            "exceso20_pct": round(float(ex.mean() * 100), 2), "t": t, "exceso_por_anio_pct": anios,
            "anios_positivos": f"{sum(1 for x in anios.values() if x > 0)} de {len(anios)}"}

def resumir(base, ev):
    b = pd.DataFrame(base)
    b["sem"] = b["Fecha"].dt.to_period("W").astype(str)
    bs = b.groupby(["pais", "sem"])["ret20"].mean().rename("bs").reset_index()
    e = pd.DataFrame(ev)
    e["sem"] = e["Fecha"].dt.to_period("W").astype(str)
    out = {"muestra_base": int(len(b)), "base_ret5_pct": round(float(b["ret5"].mean() * 100), 2),
           "base_ret10_pct": round(float(b["ret10"].mean() * 100), 2), "base_ret20_pct": round(float(b["ret20"].mean() * 100), 2),
           "base_por_pais_ret20_pct": {p: round(float(x["ret20"].mean() * 100), 2) for p, x in b.groupby("pais")},
           "entrada": "apertura de la rueda siguiente", "umbrales": {}}
    contextos = {"todos": lambda d: d, "EE. UU.": lambda d: d[d["pais"] == "USA"], "Argentina": lambda d: d[d["pais"] == "ARG"]}
    for k in ("sobre SMA200", "bajo SMA200"):
        contextos[k] = (lambda k: lambda d: d[d["sma200"] == k])(k)
    for k in ("cerca de máximos (<10% de caída)", "caída de 10% a 30%", "caída de más de 30%"):
        contextos[k] = (lambda k: lambda d: d[d["caida"] == k])(k)
    for u in UMBRALES:
        gu = e[e["umbral"] == u]
        out["umbrales"][f"{u}x"] = {nombre: resumen_grupo(f(gu), bs) for nombre, f in contextos.items()}
    n_pruebas = len(UMBRALES) * len(contextos)
    for u, d in out["umbrales"].items():
        for nombre, r in d.items():
            t = r.get("t")
            if t is None:
                continue
            p_adj = min(1.0, math.erfc(abs(t) / math.sqrt(2)) * n_pruebas)
            r["p_ajustado"] = round(p_adj, 3)
            r["lectura"] = ("no se distingue de la línea base" if abs(t) < 2 else
                            f"indicio que resiste la corrección por {n_pruebas} comparaciones" if p_adj < 0.05 else
                            f"indicio débil: no resiste la corrección por {n_pruebas} comparaciones")
    return out

def main():
    lista = S.cargar()
    base, ev, t0 = [], [], time.time()
    for i in range(0, len(lista), 20):
        lote = lista[i:i + 20]
        try:
            datos = S.bajar([m["Yahoo"] for m in lote], f"{ANIOS}y")
        except Exception as e:
            print("backtest_volumen: descarga", e)
            continue
        for m in lote:
            d = datos.get(m["Yahoo"])
            if d is None or d.empty or "Close" not in d:
                continue
            d = d.dropna(subset=["Close", "High", "Low", "Open"]).copy()
            d.index = pd.to_datetime(d.index).tz_localize(None) if getattr(d.index, "tz", None) else pd.to_datetime(d.index)
            try:
                b, e = eventos_especie(d, m)
                base += b
                ev += e
            except Exception as ex:
                print(f"{m['Yahoo']}: {ex}")
        print(f"{min(i + 20, len(lista))}/{len(lista)} | {len(base)} ruedas | {len(ev)} eventos | {time.time() - t0:.0f}s")
    res = resumir(base, ev)
    res["fecha"] = str(pd.Timestamp.today().date())
    res["nota"] = ("Análisis de datos con precios históricos de Yahoo; no es una recomendación. Evento = vela alcista con volumen mayor a X veces el promedio de 20 ruedas; "
                   "entrada en la apertura siguiente. El exceso se mide contra el promedio de la misma semana y país; la prueba usa un dato por semana. "
                   "La lista actual no incluye empresas que dejaron de cotizar (sesgo de supervivencia). Resultados pasados no garantizan resultados futuros.")
    with open("backtest_volumen.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    for u, d in res["umbrales"].items():
        r = d["todos"]
        print(f"{u}: {r.get('eventos')} eventos | exceso20 {r.get('exceso20_pct')}% | t {r.get('t')} | años positivos {r.get('anios_positivos')}")

if __name__ == "__main__":
    main()
