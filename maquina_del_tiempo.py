"""Máquina del tiempo: corre el motor REAL del screener (screener_yahoo.analizar) como si hoy fuera una fecha pasada,
sobre la serie de EE. UU. y sobre la serie BYMA en pesos, para auditar un ticker sin cálculos a mano.
Genera una tabla por fechas (semanal, mensual o diaria) con las 7 condiciones, Minervini, volumen, FVG, estructura y
techos, y una tabla diaria de volumen con su múltiplo sobre el promedio. Es lectura de datos, no una recomendación.
Uso:  python maquina_del_tiempo.py HD --desde 2026-01-01 --hasta 2026-12-10 --paso semanal --volumen 2026-10-01:2026-10-19
Salida: viaje_<ticker>.csv y viaje_<ticker>.md"""
import argparse, sys
import numpy as np
import pandas as pd
import screener_yahoo as S

VENTANA = 500

def _limpiar(d):
    d = d.dropna(subset=["Close", "High", "Low", "Open"]).copy()
    d.index = pd.to_datetime(d.index).tz_localize(None) if getattr(d.index, "tz", None) else pd.to_datetime(d.index)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    return d[(d[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]

def cargar_series(ticker):
    """Devuelve {'EE. UU.': df o None, 'BYMA (pesos)': df o None, 'fuente_byma': texto}."""
    local = ticker.endswith(".BA")
    sim = ticker[:-3] if local else ticker
    us = None
    if not local:
        d = S.bajar([ticker], "6y")[ticker]
        us = _limpiar(d) if not d.empty and "Close" in d else None
    byma, fuente = None, ""
    v, motivo, usado = S.volumen_data912([sim, sim.replace(".", "")])
    if v is not None and usado in S.OHLC_BYMA:
        byma, fuente = _limpiar(S.OHLC_BYMA[usado]), f"data912 ({usado})"
    else:
        d = S.bajar([sim + ".BA"], "6y")[sim + ".BA"]
        if not d.empty and "Close" in d:
            byma, fuente = _limpiar(d), f"Yahoo ({sim}.BA)"
    return {"EE. UU.": us, "BYMA (pesos)": byma if byma is not None and len(byma) else None, "fuente_byma": fuente or f"sin serie BYMA ({motivo})"}

def posiciones(df, desde, hasta, paso):
    """Posiciones (enteras) del índice que sirven de 'hoy' simulado: última rueda de cada semana/mes o todas."""
    idx = df.index
    sel = pd.Series(np.arange(len(idx)), index=idx)
    sel = sel[(sel.index >= pd.Timestamp(desde)) & (sel.index <= pd.Timestamp(hasta))]
    if paso == "semanal":
        sel = sel.groupby(sel.index.to_period("W")).tail(1)
    elif paso == "mensual":
        sel = sel.groupby(sel.index.to_period("M")).tail(1)
    return [int(i) for i in sel.values if i >= 220]

def corte(df, i, ticker, mercado):
    """Resultado del motor con los datos hasta la rueda i (sin mirar el futuro)."""
    sim = ticker[:-3] if ticker.endswith(".BA") else ticker
    es_byma = mercado.startswith("BYMA")
    meta = {"Símbolo": sim, "Yahoo": (sim + ".BA") if es_byma else ticker, "País": "USA", "Link": ""}
    guardado = S.P["vol_ars_min"]
    if es_byma:
        S.P["vol_ars_min"] = S.P["vol_ars_min_cedear"]
    try:
        r = S.analizar(df.iloc[max(0, i - VENTANA + 1):i + 1], meta, None, None, con_patrones=False)
    finally:
        S.P["vol_ars_min"] = guardado
    if not r:
        return None
    S.cerrar(r)
    return r

def fila(r, df, i, i0, mercado):
    sem = "".join(r.get(k, "?") for k in S.SEM[:7])
    return {"Mercado": mercado, "Fecha": str(pd.Timestamp(df.index[i]).date()), "Cierre": round(float(df["Close"].iloc[i]), 2),
            "Var. vs inicio %": round((float(df["Close"].iloc[i]) / float(df["Close"].iloc[i0]) - 1) * 100, 1),
            "Cumple": r["Cumple"], "Faltan": r["Faltan"], "Señal": r["Señal"], "Semáforo": r.get("Semáforo", ""),
            "Semáforos 7": sem, "Minervini pts": r.get("Minervini pts", ""), "Minervini": r.get("Minervini etiqueta", ""),
            "Estado": r.get("Estado calc", ""), "Fase del setup": r.get("Fase del setup", ""), "Giro reciente": r.get("Giro reciente", ""), "Vol día x20": round(float(r.get("Volumen relativo", np.nan)), 2),
            "Vol máx x (cond. 6)": round(float(r.get("Vol rel máx", np.nan)), 2), "FVG": f"{r.get('FVG tipo','')} {r.get('FVG estado','')} {('%.1f%%' % r['FVG tamaño %']) if r.get('FVG tamaño %') not in ('', None) else ''}".strip(),
            "Estructura": r.get("Est. estado", ""), "Piso multi-factor": r.get("Piso multi-factor", ""),
            "Techo 1": ("%.2f (+%.1f%%) %s" % (r["Techo 1 nivel"], r["Techo 1 dist %"], r.get("Techo 1 motivo", ""))) if r.get("Techo 1 nivel") not in ("", None) else ""}

def volumen_diario(df, desde, hasta, mercado):
    """Volumen de cada rueda, su promedio previo de 20 y de 252 ruedas, y los múltiplos (X)."""
    v = df["Volume"].astype(float)
    p20, p252 = v.rolling(20).mean().shift(1), v.rolling(252, min_periods=60).mean().shift(1)
    d = pd.DataFrame({"Mercado": mercado, "Fecha": df.index.strftime("%Y-%m-%d"), "Cierre": df["Close"].round(2).values,
                      "Vela": np.where(df["Close"] > df["Open"], "Alcista", "Bajista"), "Volumen": v.values,
                      "Prom 20r previo": p20.values, "X sobre 20r": (v / p20).values,
                      "Prom 252r previo": p252.values, "X sobre 252r": (v / p252).values}, index=df.index)
    d = d[(d.index >= pd.Timestamp(desde)) & (d.index <= pd.Timestamp(hasta))].copy()
    d["¿Cumple 4x en vela alcista?"] = np.where((d["Vela"] == "Alcista") & (d["X sobre 20r"] >= S.P["vol_x_min"]), "SÍ", "no")
    return d.reset_index(drop=True)

def gaps_periodo(df, desde, hasta, mercado):
    """Todos los FVG (>= fvg_min_pct) cuya 3ª vela cae en el período, con las fechas de las 3 velas, su zona y su estado
    al final de la serie. Permite ver si un gap alcista convivió con gaps bajistas en esas fechas."""
    o, h, l, c = (df[k].astype(float).values for k in ("Open", "High", "Low", "Close"))
    ix = df.index
    filas = []
    for tipo, i, base, techo, tam, est in S.lista_fvg(o, h, l, c):
        if pd.Timestamp(desde) <= ix[i] <= pd.Timestamp(hasta):
            filas.append({"Mercado": mercado, "Tipo": tipo, "Vela 1": ix[i - 2].strftime("%Y-%m-%d"), "Vela 3": ix[i].strftime("%Y-%m-%d"),
                          "Base": round(base, 2), "Techo": round(techo, 2), "Tamaño %": round(tam, 2), "Estado a hoy": est})
    return pd.DataFrame(filas)

def _md(df, cols=None):
    df = df[cols] if cols else df
    f = lambda x: "" if (isinstance(x, float) and np.isnan(x)) else (f"{x:,.2f}" if isinstance(x, float) else str(x))
    cab = "| " + " | ".join(df.columns) + " |\n|" + "|".join(["---"] * len(df.columns)) + "|\n"
    return cab + "\n".join("| " + " | ".join(f(x) for x in fila_) + " |" for fila_ in df.itertuples(index=False))

def ejecutar(ticker, desde, hasta, paso="semanal", vol=None, salida="."):
    series = cargar_series(ticker)
    gaps_all = []
    filas, vols, partes = [], [], [f"# Máquina del tiempo: {ticker}\n", f"Período {desde} a {hasta} · paso {paso} · motor real de screener_yahoo.py · "
                                                                    f"serie BYMA: {series['fuente_byma']}\n",
                                  "Cada fila es lo que el sistema habría mostrado ESE día, usando solo datos hasta esa rueda. No es una recomendación.\n"]
    for mercado in ("EE. UU.", "BYMA (pesos)"):
        df = series[mercado]
        if df is not None and 30 <= len(df) < 260:      # serie corta: no alcanza para las 7 condiciones, pero sí para listar los FVG
            gp = gaps_periodo(df, desde, hasta, mercado)
            partes.append(f"\n## {mercado}\n\nSerie corta ({len(df)} ruedas, desde {df.index[0].date()}): no alcanza para las 7 condiciones, se muestran solo los FVG del período.\n"
                          f"\n### FVG del período ({mercado}, mínimo {S.P['fvg_min_pct']}%)\n\n" + (_md(gp) if len(gp) else "Sin FVG en el período.") + "\n")
            if len(gp):
                gaps_all.append(gp)
            continue
        if df is None or len(df) < 260:
            partes.append(f"\n## {mercado}\n\nSin serie suficiente en este mercado.\n")
            continue
        pos = posiciones(df, desde, hasta, paso)
        if not pos:
            partes.append(f"\n## {mercado}\n\nSin ruedas en el período.\n")
            continue
        rows = []
        for i in pos:
            r = corte(df, i, ticker, mercado)
            if r:
                rows.append(fila(r, df, i, pos[0], mercado))
        t = pd.DataFrame(rows)
        filas.append(t)
        partes.append(f"\n## {mercado}\n\nÚltima rueda disponible de la serie: {df.index[-1].date()}\n\n" + _md(t, ["Fecha", "Cierre", "Var. vs inicio %", "Cumple", "Señal", "Semáforo", "Semáforos 7", "Fase del setup", "Giro reciente", "Minervini pts", "Minervini", "Vol máx x (cond. 6)", "FVG", "Estructura", "Techo 1"]) + "\n")
        partes.append("\nFaltan por fecha:\n\n" + "\n".join(f"- {x['Fecha']}: {x['Faltan'] or 'ninguna'}" for x in rows) + "\n")
        gp = gaps_periodo(df, desde, hasta, mercado)
        partes.append(f"\n### FVG del período ({mercado}, mínimo {S.P['fvg_min_pct']}%)\n\n" + (_md(gp) if len(gp) else "Sin FVG en el período.") + "\n")
        if len(gp):
            gaps_all.append(gp)
        if vol:
            a, b = vol.split(":")
            vd = volumen_diario(df, a, b, mercado)
            vols.append(vd)
            partes.append(f"\n### Volumen diario {mercado} ({a} a {b})\n\n" + _md(vd.round(2)) + "\n")
    us, by = series["EE. UU."], series["BYMA (pesos)"]
    if us is not None and len(us) >= 260 and by is not None and len(by) >= 60 and not ticker.endswith(".BA"):
        pos = posiciones(us, desde, hasta, paso)
        rows = []
        for i in pos:
            r = corte(us, i, ticker, "EE. UU.")
            if not r:
                continue
            r["Yahoo"] = ticker
            S.cond6_byma([r], {ticker: by[by.index <= us.index[i]]})      # igual que en el screener real: volumen del CEDEAR en BYMA
            S.cerrar(r)
            f = fila(r, us, i, pos[0], "Screener real")
            f["Fuente vol. cond. 6"] = r.get("Vol rel máx fuente", "")
            rows.append(f)
        if rows:
            t = pd.DataFrame(rows)
            filas.append(t)
            partes.append(f"\n## Como lo muestra el screener real (análisis del activo de EE. UU. + volumen del CEDEAR en BYMA)\n\n"
                          "El análisis de precio, baja previa, piso, estructura y FVG usa la serie larga de EE. UU.; la condición «Volumen de compra» usa el volumen del CEDEAR en BYMA cuando hay serie válida.\n\n"
                          + _md(t, ["Fecha", "Cierre", "Var. vs inicio %", "Cumple", "Señal", "Semáforo", "Semáforos 7", "Fase del setup", "Giro reciente", "Vol máx x (cond. 6)", "Fuente vol. cond. 6", "FVG", "Estructura", "Techo 1"]) + "\n")
            partes.append("\nFaltan por fecha (screener real):\n\n" + "\n".join(f"- {x['Fecha']}: {x['Faltan'] or 'ninguna'}" for x in rows) + "\n")
    sim = ticker.replace(".", "_")
    if filas:
        pd.concat(filas).to_csv(f"{salida}/viaje_{sim}.csv", index=False)
    if vols:
        pd.concat(vols).to_csv(f"{salida}/viaje_{sim}_volumen.csv", index=False)
    if gaps_all:
        pd.concat(gaps_all).to_csv(f"{salida}/viaje_{sim}_fvg.csv", index=False)
    with open(f"{salida}/viaje_{sim}.md", "w", encoding="utf-8") as f:
        f.write("\n".join(partes))
    return partes

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ticker")
    ap.add_argument("--desde", default="2026-01-01")
    ap.add_argument("--hasta", default=str(pd.Timestamp.today().date()))
    ap.add_argument("--paso", choices=("diario", "semanal", "mensual"), default="semanal")
    ap.add_argument("--volumen", default=None, help="AAAA-MM-DD:AAAA-MM-DD para la tabla diaria de volumen")
    a = ap.parse_args()
    if not a.volumen and (pd.Timestamp(a.hasta) - pd.Timestamp(a.desde)).days <= 45:
        a.volumen = f"{a.desde}:{a.hasta}"      # períodos cortos: siempre se muestra el volumen diario de EE. UU. y de BYMA
    ejecutar(a.ticker, a.desde, a.hasta, a.paso, a.volumen)
    print(open(f"viaje_{a.ticker.replace('.', '_')}.md", encoding="utf-8").read()[:3000])
