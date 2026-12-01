"""Rastreo de gráficos 1D y 1W con reglas simples y transparentes (sin librerías externas):
pivotes, soportes y resistencias, cuñas, triángulos, canales, doble piso y velas de reversión.
Material informativo, no es recomendación de inversión."""
import json
import os
import numpy as np
import pandas as pd

# Sensibilidad de las figuras W y M (se puede ajustar en parametros.json)
PP = {"patron_tol_pct": 2.5, "patron_rebote_pct": 8.0, "patron_sep_diario": 20,
      "patron_sep_semanal": 8, "patron_sep_mensual": 6}
if os.path.exists("parametros.json"):
    with open("parametros.json", encoding="utf-8") as _f:
        PP.update({k: v for k, v in json.load(_f).items() if k in PP})

def pivotes(h, l, k, desde=0):
    """Máximos y mínimos locales: el punto es el extremo de k velas a cada lado."""
    n = len(h)
    ph = [i for i in range(max(k, desde), n - k) if h[i] == h[i - k:i + k + 1].max()]
    pl = [i for i in range(max(k, desde), n - k) if l[i] == l[i - k:i + k + 1].min()]
    return ph, pl

def figura(h, l, c, ph, pl, tol):
    """Ajusta una recta a los últimos máximos y otra a los últimos mínimos y las clasifica."""
    ph, pl = ph[-4:], pl[-4:]
    if len(ph) < 3 or len(pl) < 3:
        return ""
    x1, x0 = len(c) - 1, min(ph[0], pl[0])
    mh, bh = np.polyfit(ph, h[ph], 1)
    ml, bl = np.polyfit(pl, l[pl], 1)
    sh, sl = mh / c[-1], ml / c[-1]               # pendiente por vela, en % del precio
    sup, inf = mh * x1 + bh, ml * x1 + bl         # rectas extendidas a hoy
    w0, w1 = (mh * x0 + bh) - (ml * x0 + bl), sup - inf
    conv = w0 > 0 and 0 < w1 < 0.8 * w0           # las rectas se acercan
    plano = lambda s: abs(s) <= tol
    if conv and sh < -tol and sl < -tol:
        n = "Cuña descendente"
    elif conv and sh > tol and sl > tol:
        n = "Cuña ascendente"
    elif plano(sh) and sl > tol:
        n = "Triángulo ascendente"
    elif plano(sl) and sh < -tol:
        n = "Triángulo descendente"
    elif conv and sh < -tol and sl > tol:
        n = "Triángulo simétrico"
    elif plano(sh) and plano(sl):
        n = "Rango lateral"
    elif sh > tol and sl > tol:
        n = "Canal alcista"
    elif sh < -tol and sl < -tol:
        n = "Canal bajista"
    else:
        return ""
    return n + (" · ruptura alcista" if c[-1] > sup else " · ruptura bajista" if c[-1] < inf else "")

def doble_piso(h, l, c, pl, desde, sep=20):
    """W alcista: dos mínimos parecidos (±3%) separados por un rebote de 5% o más."""
    n = len(c)
    for j in range(len(pl) - 1, 0, -1):
        a, b = pl[j - 1], pl[j]
        if b < desde or b - a < sep or abs(l[a] - l[b]) / l[a] > PP["patron_tol_pct"] / 100:
            continue
        cuello = h[a:b + 1].max()
        if cuello / max(l[a], l[b]) - 1 < PP["patron_rebote_pct"] / 100:
            continue
        if c[-1] < min(l[a], l[b]) * 0.98:           # la W se rompió hacia abajo: ya no vale
            return ""
        rup = next((x for x in range(b + 1, n) if c[x] > cuello), None)
        if rup is None:
            return "W alcista (sin confirmar)"
        return "W alcista (confirmada)" if n - 1 - rup <= 30 else ""
    return ""

def doble_techo(h, l, c, ph, desde, sep=20):
    """M: dos máximos parecidos (±3%) con una caída de 5% o más entre ellos. Normalmente es bajista;
    si el precio rompe los dos techos hacia arriba, la M fracasó y es una señal alcista."""
    n = len(c)
    for j in range(len(ph) - 1, 0, -1):
        a, b = ph[j - 1], ph[j]
        if b < desde or b - a < sep or abs(h[a] - h[b]) / h[a] > PP["patron_tol_pct"] / 100:
            continue
        cuello, techo = l[a:b + 1].min(), max(h[a], h[b])
        if 1 - cuello / techo < PP["patron_rebote_pct"] / 100:
            continue
        rup = next((x for x in range(b + 1, n) if c[x] > techo), None)
        if rup is not None:
            return "M fallida · ruptura alcista" if n - 1 - rup <= 20 else ""
        return "M bajista (confirmada)" if c[-1] < cuello else "M bajista (sin confirmar)"
    return ""

def vela(o, h, l, c):
    rng = h[-1] - l[-1]
    if rng <= 0:
        return ""
    cuerpo_bajo = min(o[-1], c[-1])
    if (cuerpo_bajo - l[-1]) >= 0.6 * rng and (h[-1] - max(o[-1], c[-1])) <= 0.25 * rng:
        return "Martillo"
    if len(c) > 1 and c[-2] < o[-2] and c[-1] > o[-1] and o[-1] <= c[-2] and c[-1] >= o[-2]:
        return "Envolvente alcista"
    return ""

def niveles(h, l, c, ph, pl):
    """Soporte = mínimo local más cercano bajo el precio; resistencia = máximo local más cercano sobre él."""
    sop = [l[i] for i in pl if l[i] < c[-1] * 0.995]
    res = [h[i] for i in ph if h[i] > c[-1] * 1.005]
    return (max(sop) if sop else np.nan), (min(res) if res else np.nan)

def taza(h, l, c, ph, cfg, v=None):
    """Taza con asa alcista (cup and handle). cfg = (largo mínimo, largo máximo, largo máximo del asa) en velas.
    Condiciones: avance previo de 15% o más; taza de 12% a 45% de profundidad con fondo redondeado
    (no en V) y centrado; borde derecho cerca del izquierdo; asa de 3% a 15% en la mitad superior de la taza.
    Estados: asa en formación, taza sin asa aún, o ruptura alcista reciente."""
    mn, mx, hmax = cfg
    n = len(c)
    for i0 in reversed(ph):
        for i1 in (p for p in ph if p > i0):
            L = i1 - i0
            if not (mn <= L <= mx) or i0 < 10:
                continue
            fondo_i = i0 + int(np.argmin(l[i0:i1 + 1]))
            fondo = l[fondo_i]
            prof = (h[i0] - fondo) / h[i0]
            if not (0.12 <= prof <= 0.45) or not (0.2 <= (fondo_i - i0) / L <= 0.8):
                continue
            if not (0.88 * h[i0] <= h[i1] <= 1.05 * h[i0]):
                continue
            if (c[i0:i1 + 1] < fondo + (h[i0] - fondo) / 3).mean() < 0.40:      # fondo redondeado, no en V
                continue
            pre = c[max(0, i0 - max(10, min(i0, L))):i0]
            if h[i0] < 1.15 * pre.min():
                continue
            asa_low = l[i1:].min()
            if asa_low < fondo + 0.5 * (h[i0] - fondo):                         # el asa debe quedar en la mitad superior
                continue
            top, hd, largo_asa = max(h[i0], h[i1]), (h[i1] - asa_low) / h[i1], n - 1 - i1
            rup = next((j for j in range(i1 + 1, n) if c[j] > top), None)
            if rup is not None:
                if n - 1 - rup > hmax:
                    continue
                est = "Taza con asa · ruptura alcista"
            elif 0.03 <= hd <= 0.15 and 3 <= largo_asa <= hmax:
                est = "Taza con asa (asa en formación)"
            elif hd < 0.03 and largo_asa <= hmax and c[-1] >= 0.95 * top:
                est = "Taza (sin asa aún)"
            else:
                continue
            if v is not None and largo_asa >= 3 and v[i1:].mean() < v[i0:i1 + 1].mean():
                est += " · volumen menor en el asa"
            return est
    return ""

def tf(df, k, ventana, tol, cfg_taza=None, sep=20):
    o, h, l, c = (df[x].astype(float).values for x in ("Open", "High", "Low", "Close"))
    n = len(c)
    if n < 30:
        return None
    desde = max(0, n - ventana)
    ph, pl = pivotes(h, l, k, desde)
    f = figura(h, l, c, ph, pl, tol)
    d = doble_piso(h, l, c, pl, desde, sep)
    m_ = doble_techo(h, l, c, ph, desde, sep)
    tz = ""
    if cfg_taza:
        ph_t, _ = pivotes(h, l, k, max(0, n - int(cfg_taza[1] * 1.5)))
        tz = taza(h, l, c, ph_t, cfg_taza, df["Volume"].astype(float).values if "Volume" in df else None)
    s, r = niveles(h, l, c, ph, pl)
    return {"patron": " | ".join(x for x in (tz, f, d, m_) if x), "soporte": s, "resistencia": r, "vela": vela(o, h, l, c)}

def patrones(df):
    """Devuelve las columnas de patrones para 1D (últimas 180 ruedas) y 1W (últimas 104 semanas)."""
    out = {}
    dia = tf(df, 5, 180, 0.0004, (35, 250, 25), PP["patron_sep_diario"])
    sem_df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float).resample("W").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    sem = tf(sem_df, 2, 104, 0.002, (7, 65, 6), PP["patron_sep_semanal"])
    for t, x in (("1D", dia), ("1W", sem)):
        x = x or {"patron": "", "soporte": np.nan, "resistencia": np.nan, "vela": ""}
        out.update({f"Patrón {t}": x["patron"], f"Soporte {t}": x["soporte"],
                    f"Resist. {t}": x["resistencia"], f"Vela {t}": x["vela"]})
    if len(sem_df) >= 15:
        c = sem_df["Close"]
        m5, m10 = c.rolling(5).mean().iloc[-1], c.rolling(10).mean().iloc[-1]
        t = "Alcista" if c.iloc[-1] > m5 > m10 else "Bajista" if c.iloc[-1] < m5 < m10 else "Lateral"
        out["S 1W"] = {"Alcista": "V", "Lateral": "A", "Bajista": "R"}[t]
    else:
        out["S 1W"] = ""
    return out


def largo(m):
    """Gráficos de 1 mes y 1 año. m = velas mensuales (Open, High, Low, Close) de todo el historial.
    1M: figuras, soportes/resistencias y velas sobre velas mensuales. 1Y: estructura de las velas anuales,
    rendimiento a 12 meses y distancia al máximo histórico."""
    campos = ("Patrón 1M", "Vela 1M", "Estructura 1Y", "S 1M", "S 1Y")
    out = {k: "" for k in campos}
    out.update({"Soporte 1M": np.nan, "Resist. 1M": np.nan, "Rend 12m %": np.nan,
                "Máx hist.": np.nan, "Caída vs máx %": np.nan})
    m = m[[x for x in ("Open", "High", "Low", "Close", "Volume") if x in m]].astype(float).dropna()
    if len(m) < 24:
        return out
    x = tf(m, 2, 60, 0.01, (6, 48, 6), PP["patron_sep_mensual"]) or {"patron": "", "soporte": np.nan, "resistencia": np.nan, "vela": ""}
    out.update({"Patrón 1M": x["patron"], "Soporte 1M": x["soporte"], "Resist. 1M": x["resistencia"],
                "Vela 1M": x["vela"]})
    c = m["Close"]
    s6, s12 = c.rolling(6).mean().iloc[-1], c.rolling(12).mean().iloc[-1]
    out["S 1M"] = "V" if c.iloc[-1] > s6 > s12 else "R" if c.iloc[-1] < s6 < s12 else "A"
    rend = c.iloc[-1] / c.iloc[-13] - 1
    mx = m["High"].max()
    out.update({"Rend 12m %": rend * 100, "Máx hist.": mx, "Caída vs máx %": (1 - c.iloc[-1] / mx) * 100})
    out["S 1Y"] = {2: "V", 1: "A", 0: "R"}[int(c.iloc[-1] > s12) + int(rend > 0)]
    try:
        a = m.resample("YE").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    except ValueError:
        a = m.resample("Y").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    if len(a) >= 3:
        hh, ll = a["High"].iloc[-3:].values, a["Low"].iloc[-3:].values
        est = ("Máx. y mín. anuales crecientes" if hh[2] > hh[1] > hh[0] and ll[2] > ll[1] > ll[0]
               else "Máx. y mín. anuales decrecientes" if hh[2] < hh[1] < hh[0] and ll[2] < ll[1] < ll[0]
               else "Mínimos anuales crecientes (posible piso)" if ll[2] > ll[1] > ll[0]
               else "Estructura anual mixta")
        out["Estructura 1Y"] = f"{est} · año en curso {(c.iloc[-1] / a['Open'].iloc[-1] - 1) * 100:+.0f}%"
    return out
