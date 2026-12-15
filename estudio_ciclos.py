"""Estudio de ciclos de precio por ticker (solo lectura: no toca el screener ni ninguna señal).

Qué hace
1) Detecta los giros grandes del precio (ZigZag con un umbral único y alto, 20%: por debajo de eso es ruido o formación de patrón; los movimientos mayores también se detectan).
2) Mide cuánto duró cada tramo de caída y cada tramo de alza de cada ticker en los últimos 10 años. Un tramo termina cuando el precio se da vuelta 20% desde su extremo: una alza de 25%, 30% o más también cuenta (el 20% es el mínimo para considerar un giro, no un tope).
3) Dice en qué punto está HOY el precio frente a SUS PROPIOS tramos anteriores (etapa), para cruzarlo con la máquina en el mapa de calor.
4) Responde con una prueba contra el azar si los plazos de un ticker se repiten más de lo esperable (series mezcladas con los mismos retornos; "regular" = el azar lo logra menos del 10% de las veces).
5) Mide si una caída más larga se sigue de un alza más grande (dentro de cada ticker).

Salidas: ciclos.csv (una fila por ticker) y ciclos_resumen.json (medianas, percentiles, pruebas y advertencias).
Es un análisis de datos, no una recomendación: resultados pasados no garantizan resultados futuros.
"""
import json, math, sys, time
import numpy as np
import pandas as pd

UMBRAL = 0.20            # único umbral de giro (20%). 15% solo se usa como chequeo de sensibilidad en el resumen
UMBRAL_CHEQUEO = 0.15
RUEDAS_MES = 21
ANIOS = 10               # ventana de estudio: 10 años (decisión del usuario; se había probado 5)
MIN_RUEDAS = 750         # ~3 años como mínimo para estudiar un ticker
MIN_TRAMOS_ETAPA = 3     # tramos completados de la misma dirección para decir en qué etapa está
MIN_TRAMOS_DIR = 3        # alzas y caídas (cada una) para evaluar si el ticker repite plazos
SIMULACIONES = 200
SEMILLA = 7


def zigzag(c, th):
    """Pivotes confirmados [(índice, precio, 'L'|'H')], tendencia actual (1 alza, -1 caída, 0 sin definir) e índice del extremo actual."""
    n = len(c)
    piv, trend = [], 0
    hi = lo = c[0]
    ihi = ilo = 0
    for i in range(1, n):
        x = c[i]
        if trend == 0:
            if x >= c[ilo] * (1 + th):
                piv.append((ilo, c[ilo], "L")); trend, hi, ihi = 1, x, i
            elif x <= c[ihi] * (1 - th):
                piv.append((ihi, c[ihi], "H")); trend, lo, ilo = -1, x, i
            else:
                if x > c[ihi]: ihi = i
                if x < c[ilo]: ilo = i
        elif trend == 1:
            if x > hi:
                hi, ihi = x, i
            elif x <= hi * (1 - th):
                piv.append((ihi, hi, "H")); trend, lo, ilo = -1, x, i
        else:
            if x < lo:
                lo, ilo = x, i
            elif x >= lo * (1 + th):
                piv.append((ilo, lo, "L")); trend, hi, ihi = 1, x, i
    return piv, trend


def tramos(piv):
    """Tramos completos entre pivotes consecutivos: lista de (dirección 'alza'|'caída', ruedas, variación %)."""
    out = []
    for (i0, p0, k0), (i1, p1, k1) in zip(piv[:-1], piv[1:]):
        out.append(("alza" if k0 == "L" else "caída", i1 - i0, (p1 / p0 - 1) * 100))
    return out


def _disp(d):
    d = np.asarray(d, float)
    return float((np.percentile(d, 75) - np.percentile(d, 25)) / np.median(d)) if len(d) and np.median(d) > 0 else np.nan


def ritmo(up, dn):
    """Dispersión relativa de los plazos, (p75 - p25) / mediana, promedio de las alzas y las caídas (cada una por separado).
    Más bajo = más parejos. Hace falta MIN_TRAMOS_DIR tramos de cada tipo."""
    if len(up) < MIN_TRAMOS_DIR or len(dn) < MIN_TRAMOS_DIR:
        return np.nan
    return float(np.mean([_disp(up), _disp(dn)]))


def prob_azar(c, th, rng, obs, sims=SIMULACIONES):
    """Fracción de series mezcladas (mismos retornos, orden al azar) cuya dispersión de plazos es igual o menor que la observada.
    Si es baja (< 10%), el azar rara vez produce plazos tan parejos. Se usa un único estadístico para que la prueba esté calibrada:
    en un ticker que sea puro azar da cerca del 10% de falsos 'regulares'. Solo cuentan las series mezcladas con tramos suficientes;
    si hay menos de 100 válidas devuelve NaN (no se evalúa)."""
    r = np.diff(np.log(c))
    vals = []
    for _ in range(sims):
        s = np.exp(np.r_[0.0, np.cumsum(rng.permutation(r))])
        tr = tramos(zigzag(s, th)[0])
        v = ritmo([t[1] for t in tr if t[0] == "alza"], [t[1] for t in tr if t[0] == "caída"])
        if v == v:
            vals.append(v)
    if len(vals) < 100:
        return np.nan
    return (sum(1 for v in vals if v <= obs) + 1) / (len(vals) + 1)


def etapa(pct):
    return "Inicio" if pct < 25 else "Medio" if pct < 60 else "Maduro" if pct < 85 else "Extendido"


def estudiar(c, fechas, th=UMBRAL, rng=None, con_azar=True):
    """Todo lo de un ticker a partir de su serie de cierres. Devuelve un dict (columnas de ciclos.csv + tramos)."""
    piv, trend = zigzag(c, th)
    tr = tramos(piv)
    up = [t[1] / RUEDAS_MES for t in tr if t[0] == "alza"]
    dn = [t[1] / RUEDAS_MES for t in tr if t[0] == "caída"]
    q = lambda v, p: round(float(np.percentile(v, p)), 1) if len(v) else ""
    r = {"Pivotes (n)": len(piv), "Alzas (n)": len(up), "Caídas (n)": len(dn),
         "Alza mediana (m)": q(up, 50), "Alza p25 (m)": q(up, 25), "Alza p75 (m)": q(up, 75),
         "Caída mediana (m)": q(dn, 50), "Caída p25 (m)": q(dn, 25), "Caída p75 (m)": q(dn, 75),
         "Tramo actual": "", "Meses en el tramo": "", "Percentil del tramo": "", "Etapa del ciclo": "", "Mediana del mismo tipo (m)": "",
         "Último giro": "", "Ritmo (dispersión)": "", "Prob. de azar (ritmo)": "", "Ritmo regular": "Sin datos"}
    if not piv or trend == 0:
        r["Etapa del ciclo"] = "Sin giros de 20%"
        return r, tr
    ult_i, ult_p, ult_k = piv[-1]
    tipo = "alza" if ult_k == "L" else "caída"        # tras un mínimo confirmado el tramo en curso es de alza
    meses = (len(c) - 1 - ult_i) / RUEDAS_MES
    previos = up if tipo == "alza" else dn
    r.update({"Tramo actual": "Alza en curso" if tipo == "alza" else "Caída en curso", "Meses en el tramo": round(meses, 1),
              "Último giro": str(pd.Timestamp(fechas[ult_i]).date()), "Variación desde el giro %": round((c[-1] / ult_p - 1) * 100, 1)})
    if len(previos) >= MIN_TRAMOS_ETAPA:
        pct = 100.0 * np.mean(np.asarray(previos) <= meses)
        r.update({"Percentil del tramo": round(pct), "Etapa del ciclo": etapa(pct), "Mediana del mismo tipo (m)": round(float(np.median(previos)), 1)})
    else:
        r["Etapa del ciclo"] = "Sin historial suficiente"
    v = ritmo([d * RUEDAS_MES for d in up], [d * RUEDAS_MES for d in dn])
    if v == v:
        r["Ritmo (dispersión)"] = round(v, 2)
        if con_azar and rng is not None:
            p = prob_azar(c, th, rng, v)
            if p == p:
                r["Prob. de azar (ritmo)"] = round(p, 3)
                r["Ritmo regular"] = "Sí" if p < 0.10 else "No"
    return r, tr


def spearman_dentro(pares_por_ticker, rng, perm=2000):
    """Correlación (Spearman, con rangos dentro de cada ticker) entre la duración de una caída y la variación de la alza siguiente.
    p-valor por permutación dentro de cada ticker."""
    X, Y = [], []
    for pares in pares_por_ticker:
        if len(pares) >= 3:
            a = pd.Series([p[0] for p in pares]).rank().values / len(pares)
            b = pd.Series([p[1] for p in pares]).rank().values / len(pares)
            X.append(a); Y.append(b)
    if not X:
        return None
    rho = lambda xs, ys: float(np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1])
    obs = rho(X, Y)
    mayor = sum(1 for _ in range(perm) if rho(X, [rng.permutation(y) for y in Y]) >= obs)
    return {"rho": round(obs, 3), "p_una_cola": round((mayor + 1) / (perm + 1), 4), "tickers": len(X), "pares": int(sum(len(x) for x in X))}


def pares_caida_alza(tr):
    """(duración de la caída en meses, variación % de la alza que la sigue)."""
    return [(tr[k][1] / RUEDAS_MES, tr[k + 1][2]) for k in range(len(tr) - 1) if tr[k][0] == "caída" and tr[k + 1][0] == "alza"]


def agrupar(filas_tr, claves):
    """Mediana y percentiles de los plazos por grupo (solo grupos con 15 tramos o más)."""
    out = {}
    for g, d in claves.items():
        up = [t[1] / RUEDAS_MES for k in d for t in filas_tr[k] if t[0] == "alza"]
        dn = [t[1] / RUEDAS_MES for k in d for t in filas_tr[k] if t[0] == "caída"]
        if len(up) + len(dn) >= 15:
            f = lambda v: {"n": len(v), "mediana": round(float(np.median(v)), 1), "p25": round(float(np.percentile(v, 25)), 1), "p75": round(float(np.percentile(v, 75)), 1)} if len(v) >= 5 else None
            out[g] = {"alza_meses": f(up), "caida_meses": f(dn)}
    return out


def binom_p(k, n, p):
    """P(X >= k) para X ~ Binomial(n, p)."""
    return float(sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1)))


def main():
    import screener_yahoo as S
    rng = np.random.default_rng(SEMILLA)
    lista = S.cargar()
    por_yahoo = {m["Yahoo"]: m for m in lista}
    tickers = list(por_yahoo)
    series = {}
    for k in range(0, len(tickers), 40):
        lote = tickers[k:k + 40]
        try:
            datos = S.bajar(lote, f"{ANIOS}y")
        except Exception as e:
            print("lote falló:", type(e).__name__, str(e)[:80]); continue
        for t in lote:
            d = datos.get(t)
            if d is not None and not d.empty and "Close" in d:
                s = d["Close"].dropna()
                s = s[s > 0]
                if len(s) >= MIN_RUEDAS:
                    series[t] = s
    print(f"Series con historia suficiente: {len(series)} de {len(tickers)}")
    filas, filas_tr, filas_tr15 = [], {}, {}
    for t, s in series.items():
        c = s.values.astype(float)
        fe = s.index
        r, tr = estudiar(c, fe, UMBRAL, rng)
        m = por_yahoo[t]
        r.update({"Símbolo": m.get("Símbolo", t), "Yahoo": t, "País": m.get("País", ""), "Sector": m.get("Sector", ""),
                  "Años de historia": round(len(c) / 252, 1)})
        filas.append(r)
        filas_tr[t] = tr
        filas_tr15[t] = tramos(zigzag(c, UMBRAL_CHEQUEO)[0])
    for t in tickers:
        if t not in series:
            m = por_yahoo[t]
            filas.append({"Símbolo": m.get("Símbolo", t), "Yahoo": t, "País": m.get("País", ""), "Sector": m.get("Sector", ""),
                          "Etapa del ciclo": "Sin historia suficiente", "Ritmo regular": "Sin datos"})
    df = pd.DataFrame(filas)
    cab = ["Símbolo", "Yahoo", "País", "Sector", "Años de historia", "Tramo actual", "Meses en el tramo", "Percentil del tramo", "Etapa del ciclo",
           "Mediana del mismo tipo (m)", "Variación desde el giro %", "Último giro", "Alzas (n)", "Caídas (n)", "Alza mediana (m)", "Alza p25 (m)",
           "Alza p75 (m)", "Caída mediana (m)", "Caída p25 (m)", "Caída p75 (m)", "Ritmo (dispersión)", "Prob. de azar (ritmo)", "Ritmo regular", "Pivotes (n)"]
    df = df.reindex(columns=cab)
    df.to_csv("ciclos.csv", index=False)

    evaluados = df[df["Ritmo regular"].isin(["Sí", "No"])]
    k, n = int((evaluados["Ritmo regular"] == "Sí").sum()), len(evaluados)
    grupos_pais, grupos_sec = {}, {}
    for t in filas_tr:
        grupos_pais.setdefault(por_yahoo[t].get("País", "?"), []).append(t)
        grupos_sec.setdefault(por_yahoo[t].get("Sector", "?") or "?", []).append(t)
    todos = list(filas_tr)
    res = {
        "fecha": str(pd.Timestamp.today().date()), "ventana_anios": ANIOS, "umbral_giro_pct": UMBRAL * 100, "tickers_estudiados": len(series), "tickers_totales": len(tickers),
        "global": agrupar(filas_tr, {"Todos": todos}).get("Todos"),
        "por_pais": agrupar(filas_tr, grupos_pais), "por_sector": agrupar(filas_tr, grupos_sec),
        "chequeo_umbral_15": agrupar(filas_tr15, {"Todos": todos}).get("Todos"),
        "ritmo_regular": {"evaluados": n, "regulares": k, "esperado_por_azar": round(0.10 * n, 1),
                          "p_binomial_una_cola": round(binom_p(k, n, 0.10), 4) if n else None,
                          "lectura": ("Los tickers con plazos parejos superan lo esperable por azar." if n and binom_p(k, n, 0.10) < 0.05
                                      else "La cantidad de tickers con plazos parejos NO supera lo esperable por azar: no hay evidencia de plazos repetidos.")},
        "caida_larga_alza_grande": spearman_dentro([pares_caida_alza(tr) for tr in filas_tr.values()], rng),
        "advertencias": [
            "Solo se estudian los tickers que hoy están en el listado: las especies que quebraron o salieron no están (sesgo de supervivencia).",
            "Los giros del ZigZag se confirman después de que el precio se aleja 20%: sirve para estudiar plazos, no para decir cuándo se habría detectado un giro.",
            "Con 20% y 10 años cada ticker tiene pocos tramos (a menudo 4 a 12): las medianas por ticker son orientativas. Los mercados de hace 8-10 años (p. ej. tecnológicas) pudieron comportarse distinto que los actuales.",
            "La etapa compara el tramo actual con los tramos completos anteriores del MISMO ticker; no es un pronóstico de cuándo termina.",
            "La prueba contra el azar usa series con los mismos retornos en orden mezclado: elimina la estructura temporal pero también el agrupamiento de volatilidad."],
    }
    json.dump(res, open("ciclos_resumen.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k_: res[k_] for k_ in ("global", "ritmo_regular", "caida_larga_alza_grande")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
