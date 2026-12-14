"""Backtest de señales con datos reales de Yahoo, sin mirar el futuro (camina día por día cada especie).
Mide, para cada conjunto de reglas, qué pasó 5, 10 y 20 ruedas después y lo compara con el promedio de TODAS las
ruedas analizadas (línea base). Incluye la señal estricta, una versión relajada (más eventos) y las lecturas nuevas
(piso multi-factor, estructura, etc.). Es un análisis de datos: resultados pasados no garantizan resultados futuros.
Salidas: backtest_senales.json y backtest_senales_eventos.csv."""
import json, math, sys, time
import numpy as np
import pandas as pd
import screener_yahoo as S

PASO = int(S.P.get("bt_paso_dias", 5))          # se evalúa cada N ruedas (más chico = más preciso y más lento)
ENFRIA = 20                                     # una especie no repite el mismo evento durante 20 ruedas
COSTO = float(S.P.get("bt_costo_pct", 0.5))     # costo de ida y vuelta supuesto (comisión + diferencia de precios), en %
ANIOS = int(S.P.get("bt_anios", 8))
VENTANA = 500                                   # ruedas que ve el motor en cada paso (igual que en el screener diario)
RELAJADO = {"vol_x_min": 3, "meses_baja_min": 6, "caida_min_pct": 15}
CONJUNTOS = {
    "A. Estricta: POTENCIAL ALTO": lambda r, rb: r["Señal"] == "POTENCIAL ALTO",
    "B. Relajada: POTENCIAL ALTO con volumen 3x, baja de 6 meses y caída de 15%": lambda r, rb: rb is not None and rb["Señal"] == "POTENCIAL ALTO",
    "C. Cumple 5 o más de 7 condiciones": lambda r, rb: int(r["Cumple"][0]) >= 5,
    "D. Cumple 5 o más de 7 y piso multi-factor": lambda r, rb: int(r["Cumple"][0]) >= 5 and r.get("Piso multi-factor") == "SÍ",
    "E. Piso multi-factor sin tendencia rota": lambda r, rb: r.get("Piso multi-factor") == "SÍ" and r.get("Minervini etiqueta") != "Débil / roto",
    "F. Estructura completa (quiebre + polaridad + gatillo)": lambda r, rb: r.get("Est. completa") == "SÍ",
    "G. CHoCH confirmado y retroceso a la zona": lambda r, rb: str(r.get("Est. estado", "")).startswith("CHoCH + retroceso"),
}

# una fila por cada condición de la estrategia, para ver cuál aporta información y cuál no
def _cumple(nombre):
    return lambda r, rb: nombre not in str(r.get("Faltan", "")).split("; ")
for _letra, _nombre in zip("HIJKLMN", S.NOMBRES):
    CONJUNTOS[f"{_letra}. Cumple la condición «{_nombre}» (sin mirar las otras)"] = _cumple(_nombre)

# pruebas de ideas nuevas ANTES de construirlas: continuación alcista, tendencia (Minervini) y FVG bajista cercano
def _sin_fvg_baj(r):
    return r.get("Sin FVG baj. reciente") == "SÍ"
CONJUNTOS.update({
    "O. Tendencia alcista completa (estado ALCISTA y Minervini 7/7)": lambda r, rb: r.get("Estado calc") == "ALCISTA" and r.get("Minervini apto") == "SÍ",
    "P. Modo continuación (ALCISTA, Minervini 6 o más de 7, flujo CMF positivo, sin FVG bajista)": lambda r, rb:
        r.get("Estado calc") == "ALCISTA" and (r.get("Minervini pts") or 0) >= 6 and (r.get("CMF 20") or 0) > 0 and _sin_fvg_baj(r),
    "Q. Giro temprano (Minervini sin tendencia completa)": lambda r, rb: str(r.get("Minervini etiqueta", "")).startswith("Giro temprano"),
    "R. Cumple 5 o más de 7 y sin FVG bajista reciente": lambda r, rb: int(r["Cumple"][0]) >= 5 and _sin_fvg_baj(r),
    "S. Piso multi-factor y sin FVG bajista reciente": lambda r, rb: r.get("Piso multi-factor") == "SÍ" and _sin_fvg_baj(r),
    "T. Volumen de compra 4x con tendencia completa": lambda r, rb: "Volumen de compra" not in str(r.get("Faltan", "")).split("; ") and r.get("Minervini apto") == "SÍ",
    "U. Volumen de compra 4x con tendencia débil o rota": lambda r, rb: "Volumen de compra" not in str(r.get("Faltan", "")).split("; ") and r.get("Minervini etiqueta") == "Débil / roto",
    "V. Solo estado ALCISTA (referencia de tendencia)": lambda r, rb: r.get("Estado calc") == "ALCISTA",
})

def evaluar_especie(df, meta):
    """Camina la especie y devuelve (base, eventos): base = retornos futuros de cada rueda analizada."""
    o, h, l, c = (df[k].astype(float).values for k in ("Open", "High", "Low", "Close"))
    n = len(c)
    base, eventos, ultimo = [], [], {}
    for i in range(220, n - 21, PASO):
        sl = slice(max(0, i - VENTANA + 1), i + 1)
        d = df.iloc[sl]
        r = S.analizar(d, meta, None, None, con_patrones=False)
        if not r:
            continue
        rb = None
        if int(r["Cumple"][0]) >= 5:                      # relajar solo puede sumar 2 condiciones: con menos de 5 no llega a 7
            guardado = {k: S.P[k] for k in RELAJADO}
            S.P.update(RELAJADO)
            try:
                rb = S.analizar(d, meta, None, None, con_patrones=False)
            finally:
                S.P.update(guardado)
        fut = {f"ret{k}": c[i + k] / c[i] - 1 for k in (5, 10, 20)}
        fut["max_alza20"] = h[i + 1:i + 21].max() / c[i] - 1
        fut["max_caida20"] = l[i + 1:i + 21].min() / c[i] - 1
        piso = r.get("Piso (mín.)")
        fut["bajo_piso"] = bool(piso and l[i + 1:i + 21].min() < piso)
        pais = meta.get("País", "USA")
        base.append({**fut, "Fecha": str(pd.Timestamp(df.index[i]).date()), "pais": pais})
        for nombre, f in CONJUNTOS.items():
            try:
                ok = f(r, rb)
            except Exception:
                ok = False
            if ok and i - ultimo.get(nombre, -999) >= ENFRIA:
                ultimo[nombre] = i
                eventos.append({"Conjunto": nombre, "Símbolo": meta["Símbolo"], "Fecha": str(pd.Timestamp(df.index[i]).date()),
                                "Precio": c[i], "Señal": r["Señal"], "Cumple": r["Cumple"], "Estado": r.get("Est. estado", ""),
                                "Minervini": r.get("Minervini etiqueta", ""), "pais": pais, **fut})
    return base, eventos

def resumir(base, eventos):
    b = pd.DataFrame(base)
    semana = lambda f: pd.to_datetime(f).dt.to_period("W").astype(str)
    if len(b):
        b["sem"] = semana(b["Fecha"])
    # lo que rindió "el mercado" esa semana, SEPARADO por país: las argentinas se miden en pesos (con inflación) y no se comparan con las de EE. UU.
    media_sem = b.groupby(["pais", "sem"])["ret20"].mean().rename("bs").reset_index() if len(b) else pd.DataFrame(columns=["pais", "sem", "bs"])
    out = {"muestra_base": int(len(b)), "base_ret20_medio_pct": round(float(b["ret20"].mean() * 100), 2) if len(b) else None,
           "base_ret20_mediana_pct": round(float(b["ret20"].median() * 100), 2) if len(b) else None,
           "base_ret5_medio_pct": round(float(b["ret5"].mean() * 100), 2) if len(b) else None,
           "base_ret10_medio_pct": round(float(b["ret10"].mean() * 100), 2) if len(b) else None,
           "base_max_caida20_medio_pct": round(float(b["max_caida20"].mean() * 100), 1) if len(b) else None,
           "paso_dias": PASO, "costo_supuesto_pct": COSTO, "conjuntos": {}}
    e = pd.DataFrame(eventos)
    if len(e):
        e["sem"] = semana(e["Fecha"])
        e = e.merge(media_sem, on=["pais", "sem"], how="left")
    for nombre in CONJUNTOS:
        g = e[e["Conjunto"] == nombre] if len(e) else pd.DataFrame()
        res = {"eventos": int(len(g)), "especies": int(g["Símbolo"].nunique()) if len(g) else 0}
        if len(g):
            ex = g["ret20"] - out["base_ret20_medio_pct"] / 100
            exs = g["ret20"] - g["bs"]                                       # exceso contra el promedio de ESA misma semana y país
            por_sem = exs.groupby(g["sem"]).mean()                           # un dato por semana: los eventos de una misma semana no son independientes
            por_pais = {}
            for p_, gp in g.groupby("pais"):
                sp = (gp["ret20"] - gp["bs"]).groupby(gp["sem"]).mean()
                por_pais[p_] = {"eventos": int(len(gp)), "exceso_pct": round(float((gp["ret20"] - gp["bs"]).mean() * 100), 2),
                                "t": round(float(sp.mean() / (sp.std() / np.sqrt(len(sp)))), 2) if len(sp) >= 8 and sp.std() else None}
            por_anio = {str(a): round(float(x.mean() * 100), 2) for a, x in exs.groupby(pd.to_datetime(g["Fecha"]).dt.year)}
            mitad = sorted(g["Fecha"])[len(g) // 2]
            res.update({
                "ret5_medio_pct": round(float(g["ret5"].mean() * 100), 2), "ret10_medio_pct": round(float(g["ret10"].mean() * 100), 2),
                "ret20_medio_pct": round(float(g["ret20"].mean() * 100), 2), "ret20_mediana_pct": round(float(g["ret20"].median() * 100), 2),
                "ret20_neto_pct": round(float((g["ret20"].mean() * 100) - COSTO), 2),
                "positivos20_pct": round(float((g["ret20"] > 0).mean() * 100), 1),
                "exceso_vs_base20_pct": round(float(ex.mean() * 100), 2),
                "exceso_misma_semana20_pct": round(float(exs.mean() * 100), 2), "por_pais": por_pais, "exceso_por_anio_pct": por_anio,
                "semanas_con_eventos": int(len(por_sem)),
                "t_exceso": round(float(por_sem.mean() / (por_sem.std() / np.sqrt(len(por_sem)))), 2) if len(por_sem) >= 8 and por_sem.std() else None,
                "t_exceso_ingenuo": round(float(ex.mean() / (ex.std() / np.sqrt(len(g)))), 2) if len(g) >= 10 and ex.std() else None,
                "max_alza20_medio_pct": round(float(g["max_alza20"].mean() * 100), 1),
                "max_caida20_medio_pct": round(float(g["max_caida20"].mean() * 100), 1),
                "bajo_piso_pct": round(float(g["bajo_piso"].mean() * 100), 1),
                "primera_mitad_ret20_pct": round(float(g[g["Fecha"] < mitad]["ret20"].mean() * 100), 2) if (g["Fecha"] < mitad).any() else None,
                "segunda_mitad_ret20_pct": round(float(g[g["Fecha"] >= mitad]["ret20"].mean() * 100), 2)})
        t = res.get("t_exceso")
        p_adj = min(1.0, math.erfc(abs(t) / math.sqrt(2)) * len(CONJUNTOS)) if t is not None else None   # corrige por mirar muchos conjuntos a la vez
        if p_adj is not None:
            res["p_ajustado"] = round(p_adj, 3)
        res["lectura"] = ("muestra insuficiente (menos de 30 eventos o 8 semanas distintas): no concluyente" if res["eventos"] < 30 or res.get("semanas_con_eventos", 0) < 8
                          else "no se distingue de la línea base (diferencia dentro del azar)" if t is None or abs(t) < 2
                          else (f"indicio que resiste la corrección por {len(CONJUNTOS)} comparaciones; confirmar en ambas mitades y por país" if p_adj < 0.05
                                else f"indicio débil: no resiste la corrección por {len(CONJUNTOS)} comparaciones"))
        out["conjuntos"][nombre] = res
    return out

def main():
    lista = S.cargar()
    base, eventos, t0 = [], [], time.time()
    for i in range(0, len(lista), 20):
        lote = lista[i:i + 20]
        try:
            datos = S.bajar([m["Yahoo"] for m in lote], f"{ANIOS}y")
        except Exception as e:
            print("backtest_senales: descarga", e)
            continue
        for m in lote:
            d = datos.get(m["Yahoo"])
            if d is None or d.empty or "Close" not in d:
                continue
            d = d.dropna(subset=["Close", "High", "Low", "Open"]).copy()
            d.index = pd.to_datetime(d.index).tz_localize(None) if getattr(d.index, "tz", None) else pd.to_datetime(d.index)
            if len(d) < 300:
                continue
            try:
                b, e = evaluar_especie(d, m)
                base += b
                eventos += e
            except Exception as ex:
                print(f"{m['Yahoo']}: {ex}")
        print(f"{min(i + 20, len(lista))}/{len(lista)} | {len(base)} ruedas | {len(eventos)} eventos | {time.time() - t0:.0f}s")
    res = resumir(base, eventos)
    res["fecha"] = str(pd.Timestamp.today().date())
    res["nota"] = ("Análisis de datos con precios históricos de Yahoo; no es una recomendación. La línea base es el promedio de todas las ruedas "
                   "analizadas. El exceso se mide contra el promedio de la misma semana (quita el efecto del mercado) y la prueba estadística usa un dato por "
                   "semana. La lista actual no incluye empresas que dejaron de cotizar (sesgo de supervivencia). Resultados pasados no garantizan resultados futuros.")
    with open("backtest_senales.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    pd.DataFrame(eventos).to_csv("backtest_senales_eventos.csv", index=False)
    for nombre, r in res["conjuntos"].items():
        print(f"{nombre}: {r['eventos']} eventos / {r['especies']} especies | ret20 {r.get('ret20_medio_pct')}% | exceso {r.get('exceso_vs_base20_pct')}% | {r['lectura']}")

if __name__ == "__main__":
    main()
