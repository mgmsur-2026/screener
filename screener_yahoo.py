"""Screener v3 (Yahoo Finance). Lee tickers.csv y parametros.json.
Por ticker: estado y etapa, 7 condiciones de entrada con semáforo (V verde, A amarillo, R rojo),
agotamiento de la baja (volumen), fuerza relativa vs S&P 500 (o MERVAL), precio en pesos (CCL/MEP),
y, para los candidatos, balances, dividendos e insiders.
Material informativo, no es recomendación de inversión."""
import csv, json, os, re, time, urllib.error, urllib.request
import numpy as np
import pandas as pd
import yfinance as yf
import patrones as PT

P = {"meses_baja_min": 9, "caida_min_pct": 20, "piso_min_dias": 5, "piso_max_dias": 120,
     "vol_usd_min": 5e6, "vol_ars_min": 2e8, "vol_x_min": 4, "fvg_min_pct": 1.0, "fvg_max_dias": 15,
     "sube_a_pct": 2.0, "sube_de_pct": 1.0, "ventana": 420, "agot_puntos_min": 3,
     "agot_vol_ratio_max": 0.8, "absorcion_vol_x": 1.5, "absorcion_rango_atr": 0.8,
     "compra_fuerte_vol_x": 3.0, "amarillo_factor": 0.75, "ruptura_cerca_pct": 2.0,
     "alerta_balance_dias": 7, "alerta_dividendo_dias": 7, "alerta_rsi": 75,
     "enriquecer_desde_cumple": 5, "dolar": "contadoconliqui", "dolar_manual": None,
     "vol_alerta_x": 4, "vol_base_dias": 252, "vol_base": "promedio", "vol_alerta_fuente": "dinamico",
     "fvg_ventana_dias": 30, "auditoria_dif_precio_pct": 25, "auditoria_dif_vol_pct": 50, "capital_usd": None, "riesgo_operacion_pct": 1.0, "stop_colchon_pct": 1.0,
     "amplitud_fuerte": 60, "amplitud_debil": 40, "panel_min_simbolos": 100,
     "meses_baja_multi": 4, "meses_baja_bonus": 6, "piso_factores_min": 3, "piso_vol_pct": 10,
     "fvg_baj_ruedas": 10, "fvg_baj_cerca_pct": 5, "pico_vol_x": 3, "minervini_rs_min": 70,
     "est_zigzag_pct": 5.0, "est_min_altos": 3, "est_tol_doble_pct": 3.0, "est_zona_pct": 1.5, "est_barrido_pct": 0.1,
     "est_pierde_pct": 1.5, "est_impulso_min_pct": 2.0, "est_gatillo_vigencia": 5,
     "techo_cluster_pct": 1.5, "techo_cerca_pct": 5.0, "techo_toque_pct": 1.5,
     "techo_zigzag_pct": 10.0, "techo_rechazo_pct": 3.0, "est_trampa_prof_pct": 3.0, "est_trampa_dias": 5,
     "vol_propio_min_dias": 20, "vol_solo_yahoo": ["YPFD"], "vol_ratio_max": 0.3,
     "vol_ars_min_cedear": 20000000, "precio_ars_tol_pct": 1.5, "byma_hist_ruedas": 10,
     "vol_ee_uu_x": 3, "vol_ee_uu_ruedas": 10, "vol_ee_uu_sigue_ruedas": 5, "cond6_fuente": "byma", "vol_post_fvg": True, "vol_antes_ruedas": 20}
if os.path.exists("parametros.json"):
    with open("parametros.json", encoding="utf-8") as _f:
        P.update(json.load(_f))

NOMBRES = ["Baja previa", "Piso", "Liquidez", "Agotamiento de baja", "Ruptura del máximo",
           "Volumen de compra", "FVG"]
SEM = ["S Baja", "S Piso", "S Liq", "S Agot", "S Ruptura", "S Vol", "S FVG", "S Esc"]
RATIOS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 16, 20, 24, 25, 30, 32, 35, 40, 48, 50, 60, 70, 72,
          75, 80, 100, 120, 150, 200, 250, 300]

def tend(x, a=20, b=50):
    """Alcista / Bajista / Lateral según precio y medias de a y b períodos."""
    x = pd.Series(x).dropna()
    if len(x) < b + 1:
        return "—"
    m1, m2 = x.rolling(a).mean().iloc[-1], x.rolling(b).mean().iloc[-1]
    return "Alcista" if x.iloc[-1] > m1 > m2 else "Bajista" if x.iloc[-1] < m1 < m2 else "Lateral"

def sv(ok, amar):
    return "V" if ok else ("A" if amar else "R")

def rsi(c, n=14):
    d = pd.Series(c).diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return float(100 - 100 / (1 + up.iloc[-1] / dn.iloc[-1])) if dn.iloc[-1] else 100.0

def estado_gap(tipo, base, techo, o, h, l, c, i):
    """Estado de un FVG según las velas posteriores a la 3ª (índice i). Regla: solo el CUERPO de una vela (apertura/cierre)
    que traspasa el borde lejano del hueco lo INVALIDA al 100%; si solo lo cruza una mecha, no cuenta.
    Alcista: invalida un cuerpo bajo la base. Bajista: invalida un cuerpo sobre el techo.
    Intacto = ninguna vela entró; Parcial = entró (cuerpo o mecha) sin invalidarlo."""
    if i + 1 >= len(c):
        return "Intacto"
    cu_lo, cu_hi = np.minimum(o, c)[i + 1:], np.maximum(o, c)[i + 1:]
    if tipo == "Alcista":
        return "Invalidado" if cu_lo.min() < base else "Parcial" if l[i + 1:].min() <= techo else "Intacto"
    return "Invalidado" if cu_hi.max() > techo else "Parcial" if h[i + 1:].max() >= base else "Intacto"

def fvg_en(h, l, c, i, minimo=None):
    """FVG alcista cuya 3ª vela es i -> (base, techo) o None."""
    m = P["fvg_min_pct"] if minimo is None else minimo
    if i >= 2 and l[i] > h[i - 2] and (l[i] - h[i - 2]) / c[i] * 100 >= m:
        return h[i - 2], l[i]
    return None

def escenarios(o, h, l, c, i, base, techo):
    """1 a 7 ruedas tras el FVG (vela i) -> (letras A-F, descartado, nota)."""
    n = len(c)
    post = list(range(i + 1, min(i + 8, n)))
    descartado = bool((np.minimum(o, c)[i + 1:] < base).any())      # el cuerpo de una vela traspasó la base del gap (una mecha sola no invalida)
    if not post:
        return [], descartado, "FVG recién formado: aún sin ruedas para evaluar"
    ref, letras = c[i], []
    if not [j for j in post if l[j] <= techo]:
        letras.append("A" if max(h[j] for j in post) >= ref * (1 + P["sube_a_pct"] / 100) else "C")
    if any(fvg_en(h, l, c, j) for j in range(i + 2, min(i + 8, n))):
        letras.append("B")
    k = next((j for j in post if h[j] >= ref * (1 + P["sube_de_pct"] / 100)), None)
    if k is not None:
        for j in post:
            if j > k and l[j] <= techo and c[j] >= base:
                lo, hi = min(o[j], c[j]), max(o[j], c[j])
                letras.append("F" if (lo >= base and hi <= techo and l[j] < base)
                              else "E" if lo <= techo else "D")
                break
    return sorted(set(letras)), descartado, ""

def agotamiento(o, h, l, c, v, piso, techo_i):
    """Puntos 0-4 de agotamiento de la baja: (1) merma de volumen en el piso, (2) absorción
    (volumen alto sin movimiento), (3) mínimo más alto, (4) más volumen comprador que vendedor."""
    n = len(c)
    cp = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - cp), abs(l - cp)))
    atr = pd.Series(tr).rolling(14).mean().values
    v20 = pd.Series(v).rolling(20).mean().shift(1).values
    baja = v[techo_i:piso + 1].mean() or 1.0
    ratio = v[max(0, piso - 10):min(n, piso + 11)].mean() / baja
    ab = sum(1 for j in range(max(21, piso - 30), min(n, piso + 16))
             if v20[j] and v[j] >= P["absorcion_vol_x"] * v20[j]
             and (h[j] - l[j]) <= P["absorcion_rango_atr"] * atr[j])
    p3 = (n - 1 - piso) >= 3 and l[piso + 1:].min() >= l[piso] * 1.005
    up = sum(v[j] for j in range(piso + 1, n) if c[j] > c[j - 1])
    dn = sum(v[j] for j in range(piso + 1, n) if c[j] < c[j - 1])
    rud = up / dn if dn else (2.0 if up else 0.0)
    pts = int(ratio <= P["agot_vol_ratio_max"]) + int(ab >= 1) + int(p3) + int(rud >= 1.1)
    return pts, ratio, ab, rud

def fuerza_rel(df, c, bench):
    if bench is None:
        return np.nan, np.nan
    try:
        b = bench.copy()
        b.index = b.index.tz_localize(None) if b.index.tz is not None else b.index
        ix = df.index.tz_localize(None) if df.index.tz is not None else df.index
        b = b.reindex(ix, method="ffill").values.astype(float)
        f = lambda k: (c[-1] / c[-k - 1] - b[-1] / b[-k - 1]) * 100 if len(c) > k else np.nan
        return f(63), f(126)
    except Exception:
        return np.nan, np.nan

PERIODOS = (("1M", 21), ("3M", 63), ("6M", 126), ("12M", 252))

def fvg_reciente(o, h, l, c):
    """Fair Value Gap más reciente (alcista o bajista) en las últimas fvg_ventana_dias ruedas.
    Alcista: el mínimo de la 3ª vela queda sobre el máximo de la 1ª (hueco hacia arriba).
    Bajista: el máximo de la 3ª vela queda bajo el mínimo de la 1ª (hueco hacia abajo).
    Calcula el tamaño, la zona, el estado (intacto, parcial, rellenado), lo que se movió el precio
    desde el gap hasta hoy y la comparación contra los precios de hace 1, 3, 6 y 12 meses."""
    n = len(c)
    vacio = {"FVG tipo": "", "FVG tamaño %": "", "FVG edad (d)": "", "FVG zona base": "", "FVG zona techo": "",
             "FVG estado": "", "FVG desde gap %": ""}
    for nom, _ in PERIODOS:
        vacio[f"FVG precio vs {nom} %"] = ""
        vacio[f"Hoy vs {nom} %"] = ""
    mn = P["fvg_min_pct"]
    for i in range(n - 1, max(2, n - 1 - int(P["fvg_ventana_dias"])), -1):
        if l[i] > h[i - 2] and (l[i] - h[i - 2]) / c[i] * 100 >= mn:
            tipo, base, techo, ref = "Alcista", h[i - 2], l[i], l[i]        # referencia: borde superior del hueco
            estado = estado_gap("Alcista", base, techo, o, h, l, c, i)
        elif h[i] < l[i - 2] and (l[i - 2] - h[i]) / c[i] * 100 >= mn:
            tipo, base, techo, ref = "Bajista", h[i], l[i - 2], h[i]        # referencia: borde inferior del hueco
            estado = estado_gap("Bajista", base, techo, o, h, l, c, i)
        else:
            continue
        out = dict(vacio)
        out.update({"FVG tipo": tipo, "FVG tamaño %": (techo - base) / c[i] * 100, "FVG edad (d)": n - 1 - i,
                    "FVG zona base": base, "FVG zona techo": techo, "FVG estado": estado,
                    "FVG desde gap %": (c[-1] / ref - 1) * 100})
        for nom, k in PERIODOS:
            if n > k + 1:
                out[f"FVG precio vs {nom} %"] = (ref / c[-1 - k] - 1) * 100
                out[f"Hoy vs {nom} %"] = (c[-1] / c[-1 - k] - 1) * 100
        return out
    return vacio

def lista_fvg(o, h, l, c, desde=0, minimo=None):
    """Todos los FVG (alcistas y bajistas) cuya 3ª vela está en [desde, n-1]. Cada uno: tipo, índice de la 3ª vela,
    base, techo, tamaño % y estado a hoy. Sirve para ver si un gap alcista convive con gaps bajistas."""
    n, m, out = len(c), (P["fvg_min_pct"] if minimo is None else minimo), []
    for i in range(max(2, desde), n):
        if l[i] > h[i - 2] and (l[i] - h[i - 2]) / c[i] * 100 >= m:
            base, techo = h[i - 2], l[i]
            est = estado_gap("Alcista", base, techo, o, h, l, c, i)
            out.append(("Alcista", i, base, techo, (techo - base) / c[i] * 100, est))
        elif h[i] < l[i - 2] and (l[i - 2] - h[i]) / c[i] * 100 >= m:
            base, techo = h[i], l[i - 2]
            est = estado_gap("Bajista", base, techo, o, h, l, c, i)
            out.append(("Bajista", i, base, techo, (techo - base) / c[i] * 100, est))
    return out

def _zigzag(c, th):
    """Pivotes confirmados [(índice, precio, 'L'|'H')] y tendencia actual (1 alza, -1 caída, 0 sin definir). Igual que estudio_ciclos."""
    piv, trend = [], 0
    hi = lo = c[0]
    ihi = ilo = 0
    for i in range(1, len(c)):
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

GIRO_TH = 0.15      # giro mínimo que se considera movimiento (15 %). Solo lectura; no entra en ninguna condición ni señal.

def giro_reciente(o, h, l, c):
    """Lectura DESCRIPTIVA del último giro del precio (últimas `ventana` ruedas), independiente del mínimo global de la ventana.
    Sirve cuando el piso global está lejano (p. ej. MU o HD: hubo una caída y rebote recientes que 'Baja previa' no ve).
    No cambia c1, c2, Cumple ni Señal. Los pivotes se miden sobre cierres con un giro mínimo del 15 %."""
    n0 = len(c)
    k = max(0, n0 - int(P["ventana"]))
    cc = c[k:]
    n = len(cc)
    piv, tr = _zigzag(cc, GIRO_TH)
    vacio = {"Giro reciente": "Sin giro relevante", "Giro detalle": "No hubo un giro de ≥%d%% en la ventana analizada." % round(GIRO_TH * 100)}
    if not piv:
        return vacio
    i0, p0, k0 = piv[-1]
    if tr == -1:                                    # caída en curso desde un techo local
        ie = i0 + int(np.argmin(cc[i0:]))
        piso_l, techo_l = ie, i0
        baja = (cc[ie] / p0 - 1) * 100
        reb = (cc[-1] / cc[ie] - 1) * 100
        etq = "Caída en curso desde techo local" if reb < GIRO_TH * 100 / 2 else "Piso local sin confirmar (rebote aún <%d%%)" % round(GIRO_TH * 100)
        det = "Techo local hace %d ruedas; bajó %.1f%% hasta el mínimo local de hace %d ruedas; desde ese mínimo rebota %+.1f%%." % (n - 1 - i0, abs(baja), n - 1 - ie, reb)
        if ie == n - 1:
            det = "Techo local hace %d ruedas; bajó %.1f%% y hoy marca el mínimo local." % (n - 1 - i0, abs(baja))
    else:                                           # alza en curso desde un piso local confirmado
        ie = i0 + int(np.argmax(cc[i0:]))
        piso_l, techo_l = i0, ie
        sube = (cc[ie] / p0 - 1) * 100
        ret = (cc[-1] / cc[ie] - 1) * 100
        etq = "Piso local reciente (≤20 ruedas) y rebote" if n - 1 - i0 <= 20 else "Alza en curso desde piso local"
        det = "Piso local hace %d ruedas (precio %.2f); subió %.1f%% hasta un máximo de hace %d ruedas; hoy %+.1f%% desde ese máximo." % (n - 1 - i0, p0, sube, n - 1 - ie, ret)
    previo = ""
    if len(piv) >= 2:
        a, b = piv[-2], piv[-1]
        previo = " Tramo anterior: %s de %.1f%% en %d ruedas." % ("alza" if a[2] == "L" else "caída", abs((b[1] / a[1] - 1) * 100), b[0] - a[0])
    gl = k + piso_l
    fv = [g for g in lista_fvg(o, h, l, c, desde=gl) if g[0] == "Alcista" and g[5] != "Invalidado"]
    fvt = " FVG alcista(s) vigente(s) formados desde ese piso local: %d." % len(fv)
    return {"Giro reciente": etq, "Giro detalle": det + previo + fvt, "Piso local (ruedas atrás)": n0 - 1 - gl,
            "Piso local precio": float(l[gl]), "Techo local (ruedas atrás)": n0 - 1 - (k + techo_l),
            "Desde piso local %": (c[-1] / c[gl] - 1) * 100, "Piso local FVG alc. vigentes": len(fv)}

def fase_setup(o, h, l, c, piso, techo_i, bos, c1):
    """Etiqueta DESCRIPTIVA de en qué punto del recorrido 'baja -> piso -> rebote' está el precio hoy. Se recalcula cada día solo con
    el precio (no guarda memoria), por eso sigue al movimiento y al paso del tiempo y puede ir hacia adelante o hacia atrás sin problema.
    No cambia ninguna señal ni condición; los umbrales (25 %, 50 %, 97 %, 10 ruedas) son de lectura, sin backtest."""
    n, dp = len(c), len(c) - 1 - piso
    reb = (c[-1] - l[piso]) / l[piso] * 100
    i_mx = piso + int(np.argmax(h[piso:]))
    mxr = h[i_mx]
    dev = (mxr - c[-1]) / (mxr - l[piso]) * 100 if mxr > l[piso] else 0.0
    out = {"Rebote desde piso %": reb, "Rebote devuelto %": dev, "Ruedas desde ruptura": (n - 1 - bos) if bos is not None else np.nan}
    if not c1:
        f, d = "Sin baja previa", "No hay caída de ≥%d%% en ≥%d meses dentro de la ventana: el modelo de reversión no aplica (puede ser tendencia alcista o continuación)." % (P["caida_min_pct"], P["meses_baja_min"])
    elif dp < P["piso_min_dias"]:
        f, d = "Cayendo / piso sin confirmar", "El mínimo es de hace %d ruedas (menos de %d): todavía puede seguir bajando." % (dp, P["piso_min_dias"])
    elif dp > P["piso_max_dias"]:
        f, d = "Caducado", "El piso tiene %d ruedas (más de %d): el setup venció. Se reinicia si el precio perfora ese mínimo." % (dp, P["piso_max_dias"])
    elif bos is None:
        f, d = "Piso en formación", "Piso de hace %d ruedas, rebote %+.1f%%, sin cerrar aún sobre el último máximo previo al piso." % (dp, reb)
    else:
        baj = [g for g in lista_fvg(o, h, l, c, desde=i_mx) if g[0] == "Bajista" and g[5] != "Invalidado"]
        extra = " Hay %d FVG bajista(s) vigente(s) formado(s) después del máximo del rebote." % len(baj) if baj else ""
        if dev >= 50:
            f, d = "Rebote devuelto", "Del rebote (+%.1f%% como máximo) ya devolvió el %.0f%%.%s" % ((mxr / l[piso] - 1) * 100, dev, extra)
        elif mxr >= 0.97 * h[techo_i] and dev >= 8:
            f, d = "Frenado en el techo de la baja", "Llegó a %.1f%% del máximo previo a la caída y retrocedió %.0f%% del rebote.%s" % (mxr / h[techo_i] * 100, dev, extra)
        elif dev >= 25 or baj:
            f, d = "Corrección del rebote", "Retrocedió %.0f%% del rebote desde su máximo (hace %d ruedas).%s" % (dev, n - 1 - i_mx, extra)
        elif n - 1 - bos <= 10:
            f, d = "Ruptura reciente", "Cerró sobre el máximo previo hace %d ruedas; rebote %+.1f%% desde el piso." % (n - 1 - bos, reb)
        else:
            f, d = "Rebote en curso", "Rebote %+.1f%% desde el piso (hace %d ruedas), sin correcciones relevantes." % (reb, dp)
    out["Fase del setup"], out["Fase detalle"] = f, d
    return out

def fvg_alcista_limpio(o, h, l, c, dias=None):
    """Gap alcista VIGENTE más reciente de las últimas fvg_ventana_dias ruedas (sin que un FVG bajista más nuevo lo oculte ni que
    uno alcista más nuevo, ya invalidado, tape a otro que sigue válido) y si está 'limpio'.
    Regla del cuerpo: solo el cuerpo de una vela invalida un gap (alcista: cuerpo bajo su base; bajista: cuerpo sobre su techo).
    Limpio = 'Sí' si no se formó ningún FVG bajista (>= fvg_min_pct) después; 'Con bajistas superados' si los hubo pero el cuerpo de una
    vela ya los traspasó todos; 'No' si queda alguno activo (Intacto o Parcial), y entonces se informa cómo reaccionó el precio ante él.
    Lectura descriptiva: no cambia la señal."""
    n = len(c)
    dias = int(P["fvg_ventana_dias"]) if dias is None else dias
    vacio = {"FVG alc. edad (d)": "", "FVG alc. zona base": "", "FVG alc. zona techo": "", "FVG alc. tamaño %": "", "FVG alc. estado": "",
             "FVG alc. respetado": "", "FVG alc. desde techo %": "", "FVG alc. vigentes": "", "FVG alc. bajistas posteriores": "",
             "FVG alc. bajistas activos": "", "FVG alc. limpio": "",
             "FVG baj. post. zona base": "", "FVG baj. post. zona techo": "", "FVG baj. post. edad (d)": "", "FVG baj. post. reacción": "",
             "FVG lectura": ""}
    gaps = lista_fvg(o, h, l, c, desde=max(2, n - 1 - dias))
    alc = [g for g in gaps if g[0] == "Alcista"]
    if not alc:
        return {**vacio, "FVG lectura": "Sin FVG alcista en los últimos %d días." % dias}
    vig = [g for g in alc if g[5] != "Invalidado"]
    _, i, base, techo, tam, est = (vig or alc)[-1]
    out = dict(vacio)
    out.update({"FVG alc. edad (d)": n - 1 - i, "FVG alc. zona base": base, "FVG alc. zona techo": techo, "FVG alc. tamaño %": tam,
                "FVG alc. estado": est, "FVG alc. vigentes": len(vig), "FVG alc. desde techo %": (c[-1] / techo - 1) * 100})
    if not vig:
        out.update({"FVG alc. respetado": "No (el cuerpo de una vela traspasó su base: invalidado)", "FVG alc. limpio": "No",
                    "FVG lectura": "Todos los gaps alcistas de los últimos %d días fueron invalidados (el cuerpo de una vela traspasó su base); se muestra el último." % dias})
        return out
    out["FVG alc. respetado"] = "Sí"
    baj = [g for g in gaps if g[0] == "Bajista" and g[1] > i]
    act = [g for g in baj if g[5] != "Invalidado"]
    out.update({"FVG alc. bajistas posteriores": len(baj), "FVG alc. bajistas activos": len(act)})
    otros = "" if len(vig) == 1 else " (hay %d gaps alcistas vigentes; se muestra el más reciente)" % len(vig)
    if not baj:
        out.update({"FVG alc. limpio": "Sí", "FVG lectura": "Gap alcista vigente y limpio: sin FVG bajistas posteriores y ningún cuerpo traspasó su base%s." % otros})
        return out
    if not act:
        out.update({"FVG alc. limpio": "Con bajistas superados",
                    "FVG lectura": "Gap alcista vigente%s. Se formaron %d FVG bajista(s) después, pero el cuerpo de una vela ya traspasó su techo: quedaron invalidados." % (otros, len(baj))})
        return out
    _, j, bb, bt, btam, best = act[-1]
    post = range(j + 1, n)
    cuerpo = next((k for k in post if max(o[k], c[k]) >= bb), None)
    mecha = next((k for k in post if h[k] >= bb), None)
    reac = ("Tocado con cuerpo sin superarlo" if cuerpo is not None else "Tocado solo con mecha" if mecha is not None else "El precio aún no lo alcanzó")
    out.update({"FVG alc. limpio": "No", "FVG baj. post. zona base": bb, "FVG baj. post. zona techo": bt, "FVG baj. post. edad (d)": n - 1 - j,
                "FVG baj. post. reacción": reac})
    out["FVG lectura"] = ("Gap alcista vigente%s con %d FVG bajista(s) activo(s) posterior(es): el último (zona %.2f a %.2f). Reacción del precio ante ese bajista: %s. "
                          "Sigue vigente mientras ningún cuerpo traspase la base %.2f; se confirma si el cuerpo de una vela supera el techo del bajista (%.2f). Una mecha sola no cuenta."
                          % (otros, len(act), bb, bt, reac.lower(), base, bt))
    return out

# ---------------------------------------------------------------------------------------------
# Fase 2: piso multi-factor, FVG bajistas recientes, picos de compra contra 12 meses y Minervini.
# Son lecturas técnicas con reglas fijas y visibles; no cambian las 7 condiciones de la señal.
# ---------------------------------------------------------------------------------------------
def piso_multifactor(o, h, l, c, v, piso, techo_i, meses, caida, vratio, ab, rud):
    """Evalúa varios factores que convergen en la zona del piso (no exige doble piso).
    Factores: merma vendedora, mínimo de volumen de 12 meses, absorción, compras grandes, reacción en una zona
    clave (FVG alcista previo o soporte previo), mínimo más alto y más volumen comprador que vendedor."""
    n = len(c)
    nivel = "≥%gm" % P["meses_baja_bonus"] if meses >= P["meses_baja_bonus"] else (
        "%g-%gm" % (P["meses_baja_multi"], P["meses_baja_bonus"]) if meses >= P["meses_baja_multi"] else "<%gm" % P["meses_baja_multi"])
    f = {"Merma vendedora": vratio <= P["agot_vol_ratio_max"]}
    roll = pd.Series(v).rolling(10).mean()
    base = roll.iloc[max(0, piso - 251):min(n, piso + 6)].dropna()
    zona = roll.iloc[max(0, piso - 5):min(n, piso + 6)].dropna()
    pct = float((base <= zona.min()).mean() * 100) if len(base) >= 100 and len(zona) else np.nan
    f["Mínimo de volumen 12m"] = (not np.isnan(pct)) and pct <= P["piso_vol_pct"]
    f["Absorción"] = ab >= 1
    v20 = pd.Series(v).rolling(20).mean().shift(1).values
    grandes = [j for j in range(max(21, piso - 10), min(n, piso + 31))
               if v20[j] and v[j] >= P["compra_fuerte_vol_x"] * v20[j] and c[j] > o[j]
               and (c[j] - l[j]) >= 0.6 * (h[j] - l[j] + 1e-9)]
    f["Compras grandes"] = len(grandes) >= 1
    zona_clave = ""
    for i in range(max(2, piso - 300), max(2, piso - 10)):        # FVG alcista previo que el piso tocó
        if l[i] > h[i - 2] and (l[i] - h[i - 2]) / c[i] * 100 >= P["fvg_min_pct"] and h[i - 2] * 0.99 <= l[piso] <= l[i]:
            zona_clave = "FVG alcista previo"
            break
    if not zona_clave:
        _, pl = PT.pivotes(h, l, 5)
        if any(max(0, piso - 300) <= j < piso - 40 and abs(l[piso] - l[j]) / l[j] <= 0.02 for j in pl):
            zona_clave = "Soporte previo"
    f["Zona clave"] = bool(zona_clave)
    f["Mínimo más alto"] = (n - 1 - piso) >= 3 and l[piso + 1:].min() >= l[piso] * 1.005
    f["Comprador > vendedor"] = rud >= 1.1
    orden = ["Absorción", "Compras grandes", "Zona clave", "Mínimo de volumen 12m", "Merma vendedora",
             "Mínimo más alto", "Comprador > vendedor"]
    hallados = [k for k in orden if f[k]]
    motivo = hallados[0] if hallados else "Sin factor claro"
    if motivo == "Zona clave":
        motivo += f" ({zona_clave})"
    ok = len(hallados) >= P["piso_factores_min"] and meses >= P["meses_baja_multi"] and caida >= P["caida_min_pct"]
    return {"Piso nivel baja": nivel, "Piso factores n": len(hallados), "Piso factores": "; ".join(hallados),
            "Piso motivo principal": motivo, "Piso multi-factor": "SÍ" if ok else "",
            "Piso vol pct 12m": pct, "Compras grandes piso": len(grandes), "Zona clave piso": zona_clave}

def fvg_bajistas(h, l, c, o=None):
    """FVG bajistas formados en las últimas fvg_baj_ruedas ruedas y todavía sin rellenar (Intacto o Parcial).
    Informa el más cercano al precio y si puede actuar como resistencia."""
    n = len(c)
    act = []
    for i in range(max(2, n - int(P["fvg_baj_ruedas"])), n):
        if h[i] < l[i - 2] and (l[i - 2] - h[i]) / c[i] * 100 >= P["fvg_min_pct"]:
            base, techo = h[i], l[i - 2]
            mx = h[i + 1:].max() if i + 1 < n else -np.inf
            cu = (np.maximum(o, c)[i + 1:].max() if o is not None else mx) if i + 1 < n else -np.inf
            if cu > techo if o is not None else cu >= techo:
                continue                                    # el cuerpo de una vela lo traspasó: gap invalidado (una mecha sola no)
            dist = max(0.0, (base / c[-1] - 1) * 100)       # 0 = el precio está dentro del gap
            act.append((dist, i, base, techo, "Parcial" if mx >= base else "Intacto", (techo - base) / c[i] * 100))
    out = {"FVG baj. activos": len(act), "Sin FVG baj. reciente": "" if act else "SÍ", "FVG baj. estado": "",
           "FVG baj. zona base": "", "FVG baj. zona techo": "", "FVG baj. edad (d)": "", "FVG baj. distancia %": "",
           "FVG baj. rol": "", "FVG baj. mayor base": "", "FVG baj. mayor tamaño %": ""}
    if act:
        dist, i, base, techo, est, _ = min(act)
        grande = max(act, key=lambda x: x[5])
        if grande[1] != i:                                  # hay otro gap activo más grande que el más cercano
            out.update({"FVG baj. mayor base": grande[2], "FVG baj. mayor tamaño %": grande[5]})
        rol = ("Precio dentro del gap: resistencia activa" if dist == 0 else
               f"Resistencia cercana (a {dist:.1f}%)" if dist <= P["fvg_baj_cerca_pct"] else f"Resistencia más arriba (a {dist:.1f}%)")
        out.update({"FVG baj. estado": est, "FVG baj. zona base": base, "FVG baj. zona techo": techo,
                    "FVG baj. edad (d)": n - 1 - i, "FVG baj. distancia %": dist, "FVG baj. rol": rol})
    return out

def picos_compra(o, c, v, piso):
    """Picos de volumen en velas alcistas tras el piso, contra el promedio corto (20 ruedas) y contra el de 12 meses."""
    n = len(c)
    cortos, largos = [], []
    for j in range(max(piso + 1, 21), n):
        if c[j] <= o[j]:
            continue
        p20 = v[j - 20:j].mean()
        b = v[max(0, j - 252):j]
        p12 = b.mean() if len(b) >= 120 else 0.0
        if p20:
            cortos.append(v[j] / p20)
        if p12:
            largos.append((v[j] / p12, j))
    umb = P["pico_vol_x"]
    mx12 = max(largos) if largos else None
    nivel = "" if not mx12 else (f"≥{P['vol_x_min']:g}x" if mx12[0] >= P["vol_x_min"] else f"{umb:g}x–{P['vol_x_min']:g}x" if mx12[0] >= umb else f"<{umb:g}x")
    return {"Pico comp. corto x": max(cortos) if cortos else "", "Pico comp. 12m x": mx12[0] if mx12 else "",
            "Pico comp. 12m hace (d)": (n - 1 - mx12[1]) if mx12 else "",
            "Picos corto n": sum(1 for x in cortos if x >= umb), "Picos 12m n": sum(1 for x, _ in largos if x >= umb),
            "Pico comp. nivel": nivel}

def minervini_calc(h, l, c, v, s50, s200):
    """Plantilla de tendencia de Minervini (7 criterios propios del precio; el 8º, fuerza relativa, se agrega luego
    con minervini_rs) y etiqueta flexible: un giro temprano no se descarta y un activo roto no pasa como limpio."""
    n = len(c)
    s150 = pd.Series(c).rolling(150).mean().values
    w = slice(max(0, n - 252), n)
    lo, hi = l[w].min(), h[w].max()
    crit = [c[-1] > s150[-1] and c[-1] > s200[-1], s150[-1] > s200[-1],
            n > 222 and s200[-1] > s200[-22], s50[-1] > s150[-1] > s200[-1], c[-1] > s50[-1],
            c[-1] >= 1.30 * lo, c[-1] >= 0.75 * hi]
    pts = int(sum(bool(x) for x in crit))
    sube50 = n > 11 and s50[-1] > s50[-11]
    if pts == 7:
        et = "Tendencia completa"
    elif c[-1] < s50[-1] < s200[-1]:
        et = "Débil / roto"
    elif c[-1] > s50[-1] and sube50:
        et = "Giro temprano (sin tendencia completa)"
    else:
        et = "En transición"
    cp = np.r_[c[0], c[:-1]]
    trp = np.maximum(h - l, np.maximum(abs(h - cp), abs(l - cp))) / c
    base = ""
    if n >= 60 and trp[-40:-10].mean():
        ratio = trp[-10:].mean() / trp[-40:-10].mean()
        seca = v[-10:].mean() / v[-50:].mean() if v[-50:].mean() else 1.0
        base = ("Contrayendo" if ratio < 0.8 else "Expandiendo" if ratio > 1.25 else "Neutra") + (" · volumen secándose" if seca < 0.8 else "")
    return {"Minervini pts": pts, "Minervini": f"{pts}/7", "Minervini etiqueta": et,
            "Minervini apto": "SÍ" if pts == 7 else "", "Base contracción": base,
            "Ret 12m calc %": (c[-1] / c[-253] - 1) * 100 if n > 252 else np.nan}

def minervini_rs(filas):
    """8º criterio de Minervini: rendimiento de 12 meses dentro del 30% superior de TU lista (no del mercado entero)."""
    vals = np.array([x.get("Ret 12m calc %", np.nan) for x in filas], dtype=float)
    ok = vals[~np.isnan(vals)]
    for r, x in zip(filas, vals):
        if np.isnan(x) or len(ok) < 20 or "Minervini pts" not in r:
            continue
        pct = float((ok <= x).mean() * 100)
        r["Minervini RS pct"] = pct
        r["Minervini"] = f"{r['Minervini pts'] + int(pct >= P['minervini_rs_min'])}/8"

# ---------------------------------------------------------------------------------------------
# Fase 3: estructura de entrada (A / AB / BB / AB+), quiebre (CHoCH) confirmado por cuerpo, retroceso a la
# zona de polaridad, barrido de liquidez y gatillo (envolvente, giro de 3 velas, martillo). Solo velas diarias.
# Reglas fijas y visibles, basadas en los esquemas de @anaconda.trader. Es lectura técnica, no recomendación.
# ---------------------------------------------------------------------------------------------
EST_COLS = ["Est. estado", "Est. completa", "Est. secuencia", "Est. nivel AB+", "Est. piso final", "Est. extremo trampa",
            "Est. quiebre", "Est. quiebre hace (d)", "Est. AA", "Est. impulso %", "Est. retroceso",
            "Est. retroceso hace (d)", "Est. gatillo", "Est. gatillo hace (d)", "Est. FVG en zona",
            "Est. dist. al nivel %", "Est. riesgo a piso %"]

def zigzag(h, l, dev):
    """Pivotes alternados por desviación porcentual: [(índice, precio, 'H' o 'L')]; solo pivotes ya confirmados."""
    piv, up = [], None
    eh, el = (0, h[0]), (0, l[0])
    for i in range(1, len(h)):
        if up is None:
            if h[i] > eh[1]:
                eh = (i, h[i])
            if l[i] < el[1]:
                el = (i, l[i])
            sube, baja = h[i] >= el[1] * (1 + dev), l[i] <= eh[1] * (1 - dev)
            if sube and (not baja or el[0] <= eh[0]):
                piv.append((el[0], el[1], "L"))
                up, eh = True, (i, h[i])
            elif baja:
                piv.append((eh[0], eh[1], "H"))
                up, el = False, (i, l[i])
        elif up:
            if h[i] > eh[1]:
                eh = (i, h[i])
            if l[i] <= eh[1] * (1 - dev):
                piv.append((eh[0], eh[1], "H"))
                up, el = False, (i, l[i])
        else:
            if l[i] < el[1]:
                el = (i, l[i])
            if h[i] >= el[1] * (1 + dev):
                piv.append((el[0], el[1], "L"))
                up, eh = True, (i, h[i])
    return piv

def gatillo_alcista(o, h, l, c, i, zona_top):
    """Gatillo en la vela i, con alguna de las velas del patrón tocando la zona: envolvente alcista, giro de 3 velas
    (vela bajista, vela chica, vela alcista que cierra sobre la mitad de la primera) o martillo."""
    rng = h[i] - l[i]
    if i >= 1 and min(l[i - 1:i + 1]) <= zona_top:
        if c[i - 1] < o[i - 1] and c[i] > o[i] and o[i] <= c[i - 1] and c[i] >= o[i - 1]:
            return "Envolvente alcista"
    if i >= 2 and min(l[i - 2:i + 1]) <= zona_top:
        b2 = o[i - 2] - c[i - 2]
        if (b2 > 0 and abs(c[i - 1] - o[i - 1]) <= 0.5 * b2 and c[i] > o[i] and c[i] > max(o[i - 1], c[i - 1])
                and c[i] >= (o[i - 2] + c[i - 2]) / 2):
            return "Giro de 3 velas"
    if rng > 0 and l[i] <= zona_top and (min(o[i], c[i]) - l[i]) >= 0.6 * rng and (h[i] - max(o[i], c[i])) <= 0.25 * rng and c[i] >= o[i]:
        return "Martillo"
    return ""

def estructura(o, h, l, c):
    n = len(c)
    out = {k: "" for k in EST_COLS}
    out["Est. estado"] = "Sin estructura bajista previa"
    piv = zigzag(h, l, P["est_zigzag_pct"] / 100)
    tol = P["est_tol_doble_pct"] / 100
    hall = None
    for k in reversed([j for j, p in enumerate(piv) if p[2] == "L"][-4:]):
        if k < 3:
            continue
        pa, pb, pc, pd_ = piv[k - 3][1], piv[k - 2][1], piv[k - 1][1], piv[k][1]
        if not (pc < pa and pd_ <= pb * (1 + tol)):            # AB+ es un alto más bajo; el último piso es más bajo o doble
            continue
        altos, j = [pc, pa], k - 5
        while j >= 0 and piv[j][1] > altos[-1]:
            altos.append(piv[j][1])
            j -= 2
        if len(altos) < int(P["est_min_altos"]):
            continue
        bajos, j = [pd_, pb], k - 4
        while j >= 0 and piv[j][1] > bajos[-1]:
            bajos.append(piv[j][1])
            j -= 2
        hall = (k, len(altos), len(bajos) - 1, pb)
        break
    if hall is None:
        return out
    k, m, nbb, pb = hall
    level, id_ = piv[k - 1][1], piv[k][0]
    jw = next((j for j in range(id_ + 1, n) if h[j] > level), None)         # primer toque (mecha)
    jb = next((j for j in range(id_ + 1, n) if c[j] > level), None)         # primer cierre (cuerpo) sobre el nivel
    fin = jb if jb is not None else n
    id2 = id_ + int(np.argmin(l[id_:fin]))
    piso = l[id2]
    trampa = (pb * (1 - P["est_trampa_prof_pct"] / 100) <= piso < pb * 0.999
              and any(c[x] >= pb for x in range(id2, min(id2 + 1 + int(P["est_trampa_dias"]), n))))
    out.update({"Est. secuencia": "A" + ("→AB" * (m - 2) if m <= 5 else f"→AB×{m - 2}") + "→AB+" + (f" · BB×{nbb}" if nbb and piso < pb * 0.999 else " · piso doble"),
                "Est. nivel AB+": level, "Est. piso final": piso, "Est. extremo trampa": "SÍ" if trampa else "",
                "Est. dist. al nivel %": (c[-1] / level - 1) * 100, "Est. riesgo a piso %": (c[-1] - piso) / c[-1] * 100})
    if jb is None:
        if jw is None:
            out["Est. estado"] = "Estructura bajista · sin quiebre"
        else:
            out.update({"Est. quiebre": "Mecha", "Est. quiebre hace (d)": n - 1 - jw,
                        "Est. estado": "Quiebre solo con mecha (sin confirmación de cuerpo)"})
        return out
    out.update({"Est. quiebre": "Cuerpo", "Est. quiebre hace (d)": n - 1 - jb})
    if (c[jb + 1:] < piso).any():
        out["Est. estado"] = "Estructura invalidada (cierre bajo el piso final)"
        return out
    aa_i = jb + int(np.argmax(h[jb:]))
    out.update({"Est. AA": h[aa_i], "Est. impulso %": (h[aa_i] / level - 1) * 100})
    z_top, z_bot = level * (1 + P["est_zona_pct"] / 100), level * (1 - P["est_zona_pct"] / 100)
    jr = next((j for j in range(jb + 1, n) if l[j] <= z_top and h[jb:j].max() >= level * (1 + P["est_impulso_min_pct"] / 100)), None)
    fvg = any(g and g[0] <= z_top and g[1] >= z_bot for g in (fvg_en(h, l, c, i) for i in range(id_ + 2, n)))
    out["Est. FVG en zona"] = "SÍ" if fvg else ""
    if jr is None:
        out.update({"Est. retroceso": "Aún no", "Est. estado": "CHoCH confirmado · esperando retroceso"})
        return out
    out["Est. retroceso hace (d)"] = n - 1 - jr
    if (c[jr:] < level * (1 - P["est_pierde_pct"] / 100)).any():
        out.update({"Est. retroceso": "Polaridad perdida", "Est. estado": "Polaridad perdida · descartado"})
        return out
    barrido = any(l[x] < level * (1 - P["est_barrido_pct"] / 100) and any(c[y] >= level for y in range(x, min(x + 3, n)))
                  for x in range(jr, n))
    out["Est. retroceso"] = "Barrido de liquidez" if barrido else "Pullback limpio"
    gat = next(((gatillo_alcista(o, h, l, c, i, z_top), i) for i in range(n - 1, jr - 1, -1)
                if gatillo_alcista(o, h, l, c, i, z_top)), None)
    if gat is None:
        out["Est. estado"] = "CHoCH + retroceso (polaridad) · esperando gatillo"
        return out
    edad = n - 1 - gat[1]
    out.update({"Est. gatillo": gat[0], "Est. gatillo hace (d)": edad})
    if edad <= int(P["est_gatillo_vigencia"]):
        out.update({"Est. estado": "CHoCH + retroceso + gatillo", "Est. completa": "SÍ"})
    else:
        out["Est. estado"] = "Retroceso con gatillo vencido (el movimiento ya pasó)"
    return out

# ---------------------------------------------------------------------------------------------
# Fase 4: mapa de techos (resistencias por encima del precio) y lectura orientativa del más cercano.
# Las lecturas (Alta / Media / Baja) suman puntos con reglas simples y visibles; NO son probabilidades.
# ---------------------------------------------------------------------------------------------
TECHO_COLS = ["Techos n", "Techos resumen", "Techo 1 nivel", "Techo 1 dist %", "Techo 1 motivo", "Techo 1 R/B",
              "Techo 1 toques previos", "Techo 1 alcance", "Techo 1 rechazo", "Techo 1 retesteo", "Techo 1 ruptura",
              "Techo 1 por qué", "Techo 2 nivel", "Techo 2 dist %", "Techo 2 motivo", "Techo 2 R/B", "Techo 3 nivel", "Techo 3 dist %",
              "Techo 3 motivo", "Techo 3 R/B"]

def _num(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None

def techos(o, h, l, c, v, s50, s200, r, meta, piso_low):
    """Hasta 3 techos por encima del precio, con el motivo de cada uno (máximo previo, máximo de 52 semanas o de
    2 años, medias de 50/150/200, resistencias de 1D/1W/1M, FVG bajista sin mitigar, objetivo de analistas).
    Niveles a menos de techo_cluster_pct se agrupan (más motivos = más confluencia)."""
    n = len(c)
    px = c[-1]
    out = {k: "" for k in TECHO_COLS}
    out["Techos n"] = 0
    out["Techos resumen"] = "Sin resistencias por encima (el precio está en máximos del período)"
    cand = []
    piv = zigzag(h, l, P["est_zigzag_pct"] / 100)
    for _, p, t in zigzag(h, l, P["techo_zigzag_pct"] / 100):      # solo máximos de swings grandes (no ruido)
        if t == "H":
            cand.append((p, "Máximo previo"))
    hi52, hi2 = h[-252:].max(), h.max()
    cand.append((hi52, "Máximo 52s"))
    if hi2 > hi52 * 1.01:
        cand.append((hi2, "Máximo 2 años"))
    s150 = pd.Series(c).rolling(150).mean().values
    for nom, s in (("SMA50", s50), ("SMA150", s150), ("SMA200", s200)):
        if not np.isnan(s[-1]):
            cand.append((s[-1], nom))
    for k in ("Resist. 1W", "Resist. 1M"):                          # la de 1D es casi siempre ruido de corto plazo
        cand.append((_num(r.get(k)), "Resistencia " + k[-2:]))
    cand.append((_num(r.get("FVG baj. zona base")), "FVG bajista"))
    cand.append((_num(r.get("FVG baj. mayor base")), "FVG bajista mayor"))
    cand.append((_num(meta.get("Objetivo USD")), "Objetivo analistas"))
    cand = sorted((p, m) for p, m in cand if p and p > px * 1.002)
    grupos = []
    for p, m in cand:
        if grupos and p <= grupos[-1][0][0] * (1 + P["techo_cluster_pct"] / 100):
            grupos[-1].append((p, m))
        else:
            grupos.append([(p, m)])
    tops = [(float(np.mean([p for p, _ in g])), list(dict.fromkeys(m for _, m in g))) for g in grupos][:3]
    fam = lambda m: ("precio" if m in ("Máximo previo", "Resistencia 1W", "Resistencia 1M") else "máximos" if m.startswith("Máximo") else
                     "media" if m.startswith("SMA") else "FVG" if m.startswith("FVG") else m)
    if not tops:
        return out
    out["Techos n"] = len(tops)
    stop0 = piso_low * (1 - P["stop_colchon_pct"] / 100)
    partes = []
    for i, (nivel, mot) in enumerate(tops, 1):
        dist = (nivel / px - 1) * 100
        out[f"Techo {i} nivel"], out[f"Techo {i} dist %"], out[f"Techo {i} motivo"] = nivel, dist, " + ".join(mot)
        if i > 1:
            out[f"Techo {i} R/B"] = (nivel - px) / (px - stop0) if px > stop0 else ""
        partes.append(f"T{i} {nivel:.2f} (+{dist:.1f}%, {' + '.join(mot)})")
    out["Techos resumen"] = " · ".join(partes)
    # ---- lectura del techo más cercano ----
    t1, mot1 = tops[0]
    dist = (t1 / px - 1) * 100
    tol = P["techo_toque_pct"] / 100
    toques, ult = 0, -99
    for j in range(max(0, n - 252), n - 1):                         # toque con rechazo real: luego cae al menos techo_rechazo_pct
        if h[j] >= t1 * (1 - tol) and c[j] < t1 * (1 - tol / 3) and c[j + 1:j + 11].min() <= t1 * (1 - P["techo_rechazo_pct"] / 100):
            if j - ult > 5:
                toques += 1
            ult = j
    stop = piso_low * (1 - P["stop_colchon_pct"] / 100)
    out["Techo 1 toques previos"] = toques
    out["Techo 1 R/B"] = (t1 - px) / (px - stop) if px > stop else ""
    sube50 = n > 11 and s50[-1] > s50[-11]
    ret20 = (px / c[-21] - 1) if n > 21 else 0
    cmf = _num(r.get("CMF 20")) or 0
    rsi_ = _num(r.get("RSI")) or 50
    contrae = str(r.get("Base contracción", "")).startswith("Contrayendo")
    seca = v[-10:].mean() < 0.8 * v[-50:].mean() if v[-50:].mean() else False
    pico = str(r.get("Pico comp. nivel", ""))
    min_et = str(r.get("Minervini etiqueta", ""))
    fam1 = len({fam(m) for m in mot1})                               # confluencia = familias distintas, no repetir el mismo máximo
    L = lambda pts, a, b: "Alta" if pts >= a else "Media" if pts >= b else "Baja"
    # alcance: ¿puede llegar?
    pa, ra = 0, []
    if dist <= P["techo_cerca_pct"]:
        pa += 2; ra.append(f"cerca ({dist:.1f}%)")
    elif dist <= 2 * P["techo_cerca_pct"]:
        pa += 1; ra.append(f"a {dist:.1f}%")
    if px > s50[-1] and sube50:
        pa += 1; ra.append("sobre SMA50 en alza")
    if ret20 > 0:
        pa += 1; ra.append("momentum 20r positivo")
    if cmf > 0:
        pa += 1; ra.append("flujo CMF positivo")
    # rechazo: ¿puede revertir?
    pr, rr = 0, []
    if rsi_ >= 70:
        pr += 1; rr.append(f"RSI alto ({rsi_:.0f})")
    if fam1 >= 2:
        pr += 1; rr.append("confluencia de varias razones")
    if toques >= 2:
        pr += 1; rr.append(f"{toques} rechazos previos")
    if seca:
        pr += 1; rr.append("volumen secándose")
    if cmf < 0:
        pr += 1; rr.append("flujo CMF negativo")
    # retesteo: ¿lo toca más de una vez?
    pt, rt = 0, []
    if toques >= 1:
        pt += 1; rt.append(f"{toques} toque(s) previo(s)")
    if toques >= 2:
        pt += 1
    if dist <= P["techo_cerca_pct"] and contrae:
        pt += 1; rt.append("base contrayendo cerca del nivel")
    if fam1 >= 2:
        pt += 1
    # ruptura: ¿lo rompe y sigue?
    pk, rk = 0, []
    lows = [p for _, p, t in piv if t == "L"][-3:]
    if len(lows) >= 2 and all(b > a for a, b in zip(lows, lows[1:])):
        pk += 1; rk.append("mínimos crecientes")
    if contrae:
        pk += 1; rk.append("compresión previa")
    if pico.startswith("≥") or pico[:1].isdigit() and not pico.startswith("<"):
        pk += 1; rk.append("picos de compra")
    if min_et.startswith(("Tendencia completa", "Giro temprano")):
        pk += 1; rk.append("Minervini favorable")
    if cmf > 0:
        pk += 1; rk.append("flujo CMF positivo")
    out.update({"Techo 1 alcance": L(pa, 4, 2), "Techo 1 rechazo": L(pr, 3, 2), "Techo 1 retesteo": L(pt, 3, 2),
                "Techo 1 ruptura": L(pk, 4, 2),
                "Techo 1 por qué": " | ".join(f"{k}: {', '.join(x) or 'sin factores a favor'}" for k, x in
                                              (("Alcance", ra), ("Rechazo", rr), ("Retesteo", rt), ("Ruptura", rk)))})
    return out

def analizar(df, meta, bench=None, dolar=None, con_patrones=True):
    if df is None or df.empty or "Close" not in df:
        return None
    df = df.dropna(subset=["Close", "High", "Low", "Open"])
    if len(df) < 200:
        return None
    o, h, l, c = (df[k].astype(float).values for k in ("Open", "High", "Low", "Close"))
    v = df["Volume"].astype(float).fillna(0).values
    n = len(c)
    sma = lambda k: pd.Series(c).rolling(k).mean().values
    s50, s200 = sma(50), sma(200)
    es_ars = meta["Yahoo"].endswith(".BA")
    r = {"Precio": c[-1], "Cambio %": (c[-1] / c[-2] - 1) * 100,
         "Perf % 1 mes": (c[-1] / c[-22] - 1) * 100,
         "Volumen relativo": v[-1] / v[-21:-1].mean() if v[-21:-1].mean() else np.nan,
         "RSI": rsi(c),
         # volumen del ACTIVO ANALIZADO (EE. UU. para los CEDEARs, BYMA para las locales): no es el volumen de BYMA del CEDEAR
         "Vol subyacente hoy": v[-1], "Vol subyacente prom 12m": float(v[-253:-1].mean()) if n > 30 else np.nan,
         "Mercado vol subyacente": "BYMA (.BA)" if meta["Yahoo"].endswith(".BA") else "EE. UU."}
    mfv = ((c - l) - (h - c)) / np.where(h - l == 0, np.nan, h - l) * v
    r["CMF 20"] = float(np.nansum(mfv[-20:]) / v[-20:].sum()) if v[-20:].sum() else np.nan
    r["FR 3m %"], r["FR 6m %"] = fuerza_rel(df, c, bench)
    s200c = s200[-1]
    ret1a = c[-1] / c[-253] - 1 if n > 252 else 0.0
    r["Tend. Anual"] = "Alcista" if ret1a > .10 and c[-1] > s200c else "Bajista" if ret1a < -.10 and c[-1] < s200c else "Lateral"
    try:
        r["Tend. 1W"] = tend(df["Close"].astype(float).resample("W").last(), 5, 10)
    except Exception:
        r["Tend. 1W"] = "—"
    r["Tend. 1D"], r["Tend. 4H"] = tend(c, 20, 50), ""
    # ---- precio en pesos (comparable con el gráfico de BYMA) ----
    r["Tipo especie"] = "Local" if es_ars else "CEDEAR"
    r["Precio ARS"], r["Ratio"] = (c[-1], 1) if es_ars else ("", meta.get("Ratio", ""))   # local: se opera la acción misma (ratio 1)
    r["Ratio fuente"] = "Local (ratio 1)" if es_ars else ""
    if not es_ars and dolar:
        ratio = float(meta["Ratio"]) if meta.get("Ratio") else None
        px = float(meta.get("Precio Excel ARS") or 0)
        r["Ratio fuente"] = (meta.get("Ratio fuente") or "manual (tickers.csv / ajustes.csv)") if ratio else ""
        if ratio is None and px > 0:
            r["Ratio fuente"] = "estimado con el precio del Excel"
            raw = c[-1] * dolar / px
            # los ratios de CEDEAR son números enteros: se redondea al entero (o a 5 / 25 si es grande)
            ratio = max(1, round(raw)) if raw < 50 else (5 * round(raw / 5) if raw < 200 else 25 * round(raw / 25))
        if ratio:
            r["Precio ARS"], r["Ratio"] = c[-1] * dolar / ratio, ratio
    # ---- estado y etapa ----
    w = slice(max(0, n - 252), n)
    pos = (c[-1] - l[w].min()) / (h[w].max() - l[w].min() + 1e-9)
    if c[-1] > s50[-1] > s200[-1]:
        est, etapa = "ALCISTA", "Inicio" if pos < .40 else "Medio" if pos < .75 else "Final"
    elif c[-1] < s50[-1] < s200[-1]:
        est, etapa = "BAJISTA", "Inicio" if pos > .60 else "Medio" if pos > .25 else "Final"
    else:
        est, dias = "ACUMULACION", 10
        for k in range(10, 121):
            seg = c[-k:]
            if (seg.max() - seg.min()) / seg.mean() <= .20:
                dias = k
        etapa = "Inicio" if dias < 20 else "Medio" if dias < 60 else "Final"
    r.update({"Estado calc": est, "Etapa": etapa, "Pos 52s %": pos * 100})
    r["Sobre SMA50"], r["Sobre SMA200"] = int(c[-1] > s50[-1]), int(c[-1] > s200[-1])
    r["Máx 52s 5d"] = int(any(h[j] >= h[max(0, j - 251):j].max() for j in range(n - 5, n)))
    r["Mín 52s 5d"] = int(any(l[j] <= l[max(0, j - 251):j].min() for j in range(n - 5, n)))
    # ---- condiciones ----
    af = P["amarillo_factor"]
    ini = max(0, n - int(P["ventana"]))
    piso = ini + int(np.argmin(l[ini:]))
    techo_i = ini + int(np.argmax(h[ini:piso + 1]))
    meses = (piso - techo_i) / 21
    caida = (h[techo_i] - l[piso]) / h[techo_i] * 100
    dp = n - 1 - piso
    M, C = P["meses_baja_min"], P["caida_min_pct"]
    c1 = meses >= M and caida >= C
    c2 = P["piso_min_dias"] <= dp <= P["piso_max_dias"]
    usd = c * v
    vmin = P["vol_ars_min"] if es_ars else P["vol_usd_min"]
    m3, m6 = usd[-63:].mean(), usd[-126:].mean()
    c3 = m3 >= vmin and m6 >= vmin
    pts, vratio, ab, rud = agotamiento(o, h, l, c, v, piso, techo_i)
    c7 = pts >= P["agot_puntos_min"]
    nivel, bos = np.nan, None
    if piso - ini >= 5:      # hace falta historia previa al piso para hallar el último máximo
        nivel = h[max(ini, piso - 20):piso].max()
        bos = next((j for j in range(piso + 1, n) if c[j] > nivel), None)
    c4 = bos is not None
    gap = None
    if c4:
        for i in range(max(bos, n - 1 - int(P["fvg_max_dias"])), n):
            g = fvg_en(h, l, c, i)
            if g:
                gap = (i, *g)
                break
    c6 = gap is not None
    fin = gap[0] if c6 else n - 1
    mx = 0.0
    fin_v = n - 1 if P.get("vol_post_fvg") else fin       # el pico de compra puede venir ANTES o DESPUÉS del FVG (hasta hoy)
    for j in range(max(21, fin - int(P["vol_antes_ruedas"])), fin_v + 1):
        prom = v[j - 20:j].mean()
        if prom and c[j] > o[j]:
            mx = max(mx, v[j] / prom)
    c5 = mx >= P["vol_x_min"]
    vol_ini, vol_fin = max(21, fin - int(P["vol_antes_ruedas"])), fin_v
    chico = any(fvg_en(h, l, c, i, P["fvg_min_pct"] * af) for i in
                range(max(piso + 2, n - 1 - int(P["fvg_max_dias"])), n))
    letras, desc, nota = [], False, ""
    if c6:
        letras, desc, nota = escenarios(o, h, l, c, *gap)
    conds = [c1, c2, c3, c7, c4, c5, c6]
    r["S Baja"] = sv(c1, meses >= M * af and caida >= C * af)
    r["S Piso"] = sv(c2, 1 <= dp < P["piso_min_dias"] or P["piso_max_dias"] < dp <= P["piso_max_dias"] * 1.5)
    r["S Liq"] = sv(c3, max(m3, m6) >= vmin * af)
    r["S Agot"] = sv(c7, pts == P["agot_puntos_min"] - 1)
    r["S Ruptura"] = sv(c4, not c4 and not np.isnan(nivel) and c[-1] >= nivel * (1 - P["ruptura_cerca_pct"] / 100))
    r["S Vol"] = sv(c5, mx >= P["vol_x_min"] * af)
    r["S FVG"] = sv(c6, chico)
    r["S Esc"] = "R" if (not c6 or desc) else ("V" if letras else "A")
    r.update(fvg_reciente(o, h, l, c))
    for nom, fn in (("fase del setup", lambda: fase_setup(o, h, l, c, piso, techo_i, bos, c1)),
                    ("giro reciente", lambda: giro_reciente(o, h, l, c)),
                    ("FVG alcista limpio", lambda: fvg_alcista_limpio(o, h, l, c)),
                    ("piso multi-factor", lambda: piso_multifactor(o, h, l, c, v, piso, techo_i, meses, caida, vratio, ab, rud)),
                    ("FVG bajistas", lambda: fvg_bajistas(h, l, c, o)), ("picos de compra", lambda: picos_compra(o, c, v, piso)),
                    ("Minervini", lambda: minervini_calc(h, l, c, v, s50, s200)),
                    ("estructura", lambda: estructura(o, h, l, c))):
        try:
            r.update(fn())
        except Exception as e:
            print(f"{meta['Yahoo']}: {nom} ({e})")
    if con_patrones:
        try:
            r.update(PT.patrones(df))
        except Exception as e:
            print(f"{meta['Yahoo']}: patrones ({e})")
    try:
        r.update(techos(o, h, l, c, v, s50, s200, r, meta, l[piso]))
    except Exception as e:
        print(f"{meta['Yahoo']}: techos ({e})")
    # ---- desglose descriptivo de lo que falta para 7/7 (no cambia ninguna condición) ----
    mon = "ARS" if es_ars else "USD"
    prev_x, prev_f = 0.0, ""
    for j in range(max(21, vol_ini - 60), vol_ini):
        pr = v[j - 20:j].mean()
        if pr and c[j] > o[j] and v[j] / pr > prev_x:
            prev_x, prev_f = v[j] / pr, str(pd.Timestamp(df.index[j]).date())
    falta = []
    if not c1:
        falta.append("Baja previa: caída %.1f%% en %.1f meses (pide ≥%d%% y ≥%d meses)" % (caida, meses, C, M))
    if not c2:
        falta.append("Piso: el mínimo de la ventana es de hace %d ruedas (pide entre %d y %d)" % (dp, P["piso_min_dias"], P["piso_max_dias"]))
    if not c3:
        falta.append("Liquidez: %s (3m) / %s (6m) %s por día frente al mínimo %s" % (f"{m3:,.0f}", f"{m6:,.0f}", mon, f"{vmin:,.0f}"))
    if not c7:
        falta.append("Agotamiento de baja: %d de 4 puntos (pide ≥%d)" % (pts, P["agot_puntos_min"]))
    if not c4:
        falta.append("Ruptura del máximo: " + ("falta historia previa al piso para medirla" if np.isnan(nivel) else "el precio (%.2f) aún no cerró sobre %.2f" % (c[-1], nivel)))
    if not c5:
        t = "Volumen de compra: %.1fx en la ventana analizada (pide ≥%.0fx en vela alcista)" % (mx, P["vol_x_min"])
        if prev_x >= P["vol_x_min"]:
            t += "; hubo %.1fx el %s pero fuera de la ventana (empieza %d ruedas antes del gap)" % (prev_x, prev_f, int(P["vol_antes_ruedas"]))
        falta.append(t)
    if not c6:
        falta.append("FVG alcista: " + ("se busca recién después de la ruptura del máximo" if not c4 else
                     "ningún gap alcista ≥%.1f%% en las últimas %d ruedas desde la ruptura (la ruptura fue hace %d ruedas)" % (P["fvg_min_pct"], P["fvg_max_dias"], n - 1 - bos)))
    r["Falta detalle"] = " | ".join(falta) if falta else "Cumple las 7 condiciones"
    todas = all(conds)
    if todas and desc:
        senal = "CUMPLIÓ TODO · DESCARTADO"
    elif todas and letras and c[-1] >= gap[1] and c[-1] > nivel:
        senal = "POTENCIAL ALTO"
    elif todas or sum(conds) >= 4:
        senal = "EN SEGUIMIENTO"
    else:
        senal = "—"
    fuertes = sum(1 for j in range(max(21, n - 10), n) if v[j] >= P["compra_fuerte_vol_x"] * v[j - 20:j].mean()
                  and c[j] > o[j] and (c[j] - l[j]) >= 0.7 * (h[j] - l[j] + 1e-9))
    alertas = []
    if r["RSI"] > P["alerta_rsi"]:
        alertas.append(f"RSI alto ({r['RSI']:.0f})")
    if not np.isnan(r["FR 3m %"]) and r["FR 3m %"] < 0:
        alertas.append("Fuerza relativa 3m negativa")
    if not np.isnan(r["CMF 20"]) and r["CMF 20"] < 0:
        alertas.append("Flujo de dinero (CMF) negativo")
    if sum(conds) >= 5 and r.get("S 1W") == "R":
        alertas.append("Semanal aún bajista")
    if sum(conds) >= 5 and any("M bajista (confirmada)" in str(r.get(k, "")) for k in ("Patrón 1D", "Patrón 1W")):
        alertas.append("Doble techo (M) confirmado")
    if sum(conds) >= 5 and r.get("Minervini etiqueta") == "Débil / roto":
        alertas.append("Tendencia débil/rota (Minervini)")
    stop = l[piso] * (1 - P["stop_colchon_pct"] / 100)
    riesgo_u, unidades, monto, cedears = c[-1] - stop, "", "", ""
    if not es_ars and P.get("capital_usd") and riesgo_u > 0:
        u = int(min(P["capital_usd"] * P["riesgo_operacion_pct"] / 100 / riesgo_u, P["capital_usd"] / c[-1]))
        unidades, monto = u, u * c[-1]
        if r.get("Ratio"):
            cedears = int(u * float(r["Ratio"]))
    if not es_ars:
        try:
            r.update(alerta_ee_uu(pd.Series(v, index=df.index), o, c))
        except Exception as e:
            print(f"{meta['Yahoo']}: alerta de volumen de EE. UU. ({e})")
    r.update({"Piso (mín.)": l[piso], "Stop sugerido": stop,
              "Riesgo a stop %": riesgo_u / c[-1] * 100 if riesgo_u > 0 else "",
              "Unidades (EE. UU.)": unidades, "Monto USD": monto, "CEDEARs a comprar": cedears})
    r.update({"Señal": senal, "Escenario": "".join(letras) if c6 else "", "Cumple": f"{sum(conds)}/7",
              "Faltan": "; ".join(f for f, ok in zip(NOMBRES, conds) if not ok),
              "Baja meses": meses, "Caída %": caida, "Días desde piso": dp,
              "Riesgo piso %": (c[-1] - l[piso]) / c[-1] * 100,
              "Agotamiento": f"{pts}/4", "Vol zona piso / baja": vratio, "Días absorción": ab,
              "Vol compra / venta": rud, "Vol rel máx": mx, "Compra fuerte 10r": fuertes,
              "Vol rel máx fuente": "BYMA (local)" if es_ars else "EE. UU.",
              "Vol ventana ini": str(pd.Timestamp(df.index[vol_ini]).date()), "Vol ventana fin": str(pd.Timestamp(df.index[vol_fin]).date()),
              "Geometría señal": ("DESC" if (c6 and desc) else "PA" if (c6 and letras and c[-1] >= gap[1] and c[-1] > nivel) else ""),
              "FVG %": (gap[2] - gap[1]) / c[gap[0]] * 100 if c6 else 0.0,
              "FVG días": n - 1 - gap[0] if c6 else "", "Nota": nota,
              "Alertas": "; ".join(alertas), "Balance": "", "Dividendo": "", "Insiders 60d": ""})
    return {**meta, **r}

def alerta_ee_uu(vs, o, c):
    """Alerta INDEPENDIENTE con el volumen del activo de EE. UU.: volumen de compra (vela alcista) de las últimas ruedas
    comparado con el promedio de las 20 ruedas previas. No depende de BYMA ni cambia las 7 condiciones."""
    xu, rr = float(P["vol_ee_uu_x"]), int(P["vol_ee_uu_ruedas"])
    x20 = (vs / vs.rolling(20).mean().shift(1)).replace([np.inf, -np.inf], np.nan)
    x = x20.where(pd.Series(c > o, index=vs.index))
    rec = x.iloc[-rr:].dropna()
    mxu = float(rec.max()) if len(rec) else np.nan
    fch = str(pd.Timestamp(rec.idxmax()).date()) if len(rec) else ""
    nivel = "≥4x" if mxu >= float(P["vol_x_min"]) else f"≥{xu:g}x" if mxu >= xu else ""
    h60 = x.iloc[-60:].dropna()
    al = h60[h60 >= xu]
    txt = "; ".join(f"{pd.Timestamp(d).date()} ({val:.1f}x)" for d, val in al.items())
    return {"Alerta volumen EE. UU.": nivel, "EE. UU. compra máx x (10r)": mxu, "EE. UU. compra fecha": fch,
            "EE. UU. alertas 60r (n)": len(al), "EE. UU. alertas 60r (fechas)": txt}

def cerrar(row):
    """Semáforo general: verde = POTENCIAL ALTO sin alertas; amarillo = POTENCIAL ALTO con alertas
    o candidato cercano (5 o más de 7 condiciones, sin haber sido descartado); rojo = el resto."""
    senal, cumple = row["Señal"], int(row["Cumple"][0])
    if senal == "POTENCIAL ALTO":
        row["Semáforo"] = "A" if row["Alertas"] else "V"
    elif "DESCARTADO" in senal:
        row["Semáforo"] = "R"
    else:
        row["Semáforo"] = "A" if cumple >= 5 else "R"

def enriquecer(row):
    """Balances, dividendos e insiders (solo candidatos, para no saturar a Yahoo)."""
    if row["País"] != "USA":
        return
    al, hoy = [], pd.Timestamp.today().normalize()
    try:
        h1 = yf.download(row["Yahoo"], period="60d", interval="1h", progress=False, auto_adjust=False)
        if isinstance(h1.columns, pd.MultiIndex):
            h1.columns = h1.columns.get_level_values(0)
        row["Tend. 4H"] = tend(h1["Close"].astype(float).resample("4h").last(), 20, 50)
    except Exception:
        pass
    try:
        tk = yf.Ticker(row["Yahoo"])
        cal = tk.calendar or {}
        for e in (cal.get("Earnings Date") or [])[:1]:
            d = (pd.Timestamp(e) - hoy).days
            row["Balance"] = str(pd.Timestamp(e).date())
            if 0 <= d <= P["alerta_balance_dias"]:
                al.append(f"Balance en {d} días")
        ex = cal.get("Ex-Dividend Date")
        div = tk.dividends
        if len(div):
            idx = div.index.tz_localize(None) if div.index.tz is not None else div.index
            if (hoy - idx[-1]).days > 730:
                row["Dividendo"] = "No paga (último pago hace más de 2 años)"
            else:
                row["Dividendo"] = f"{div.iloc[-1]:.2f} USD (último {idx[-1].date()}; {int((idx > hoy - pd.Timedelta(days=365)).sum())} pagos/año)"
        if ex is not None:
            d = (pd.Timestamp(ex) - hoy).days
            row["Dividendo"] = (row["Dividendo"] + f" · ex-div {pd.Timestamp(ex).date()}").strip(" ·")
            if 0 <= d <= P["alerta_dividendo_dias"]:
                al.append(f"Ex-dividendo en {d} días")
        ins = tk.insider_transactions
        if ins is not None and len(ins):
            fch = pd.to_datetime(ins.get("Start Date"), errors="coerce")
            txt = ins.get("Text", ins.get("Transaction", pd.Series("", index=ins.index))).astype(str)
            row["Insiders 60d"] = int(((fch > hoy - pd.Timedelta(days=60)) & txt.str.contains("Purchase|Buy", case=False)).sum())
    except Exception as e:
        print(f"{row['Yahoo']}: sin datos de balance/dividendo ({e})")
    row["Alertas"] = "; ".join(x for x in [row["Alertas"]] + al if x)

UA = {"User-Agent": "Mozilla/5.0 (screener)"}

def _json(url, intentos=2):
    for k in range(intentos):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20) as r:
                return json.load(r)
        except Exception as e:
            if "429" in str(e):
                time.sleep(3)
            elif k == intentos - 1:
                print(f"{url}: {e}")
    return None

def dolar():
    """Dólar CCL o MEP: manual, data912.com, dolarapi.com (en ese orden)."""
    if P.get("dolar_manual"):
        return float(P["dolar_manual"])
    tipo12 = {"contadoconliqui": "ccl", "bolsa": "mep"}.get(P["dolar"], "ccl")
    d = _json(f"https://data912.com/live/{tipo12}")
    fila = d[0] if isinstance(d, list) and d else d
    if isinstance(fila, dict):
        for c in ("mark", "c", "venta", "px_ask", "ask", "price", "last"):
            if isinstance(fila.get(c), (int, float)) and fila[c] > 100:
                return float(fila[c])
        print("data912 /live: no reconocí los campos:", list(fila)[:12])
    d = _json(f"https://dolarapi.com/v1/dolares/{P['dolar']}")
    try:
        return float(d["venta"])
    except Exception:
        return None

def dolar_implicito():
    """CCL implícito = acción local en pesos x relación / ADR en dólares (mediana de varios pares)."""
    pares = [("YPFD.BA", "YPF", 1), ("GGAL.BA", "GGAL", 10), ("BMA.BA", "BMA", 10),
             ("PAMP.BA", "PAM", 25), ("CEPU.BA", "CEPU", 10)]
    try:
        d = bajar([x for p in pares for x in p[:2]], "5d")
        vals = []
        for loc, adr, k in pares:
            a, b = d[loc]["Close"].dropna(), d[adr]["Close"].dropna()
            if len(a) and len(b):
                vals.append(float(a.iloc[-1] * k / b.iloc[-1]))
        print("CCL implícito por par:", [round(v) for v in vals])
        return float(np.median(vals)) if len(vals) >= 2 else None
    except Exception as e:
        print("dólar implícito:", e)
        return None

def _extras(lista):
    """Suma las especies de tickers_extra.csv (Símbolo, Yahoo, País, Empresa, Rubro) que no estén ya en la lista.
    Sirve para agregar acciones sin editar el Excel ni tickers.csv."""
    if not os.path.exists("tickers_extra.csv"):
        return lista
    claves = list(lista[0].keys()) if lista else ["Símbolo", "Yahoo", "País", "Empresa", "Rubro", "Link"]
    ya = {m.get("Yahoo") for m in lista} | {m.get("Símbolo") for m in lista}
    n = 0
    with open("tickers_extra.csv", encoding="utf-8") as f:
        for x in csv.DictReader(f):
            y = (x.get("Yahoo") or "").strip()
            sim = (x.get("Símbolo") or y.replace(".BA", "")).strip()
            if not y or y in ya or sim in ya:
                continue
            m = {k: "" for k in claves}
            m.update({"Símbolo": sim, "Yahoo": y, "País": (x.get("País") or ("ARG" if y.endswith(".BA") else "USA")).strip(),
                      "Empresa": x.get("Empresa", ""), "Rubro": x.get("Rubro", ""),
                      "Link": (x.get("Link") or f"https://es.tradingview.com/chart/Cca9Jwsq/?symbol=BCBA%3A{sim}")})
            lista.append(m)
            ya |= {y, sim}
            n += 1
    print(f"tickers_extra.csv: {n} especies agregadas")
    return lista

def _ajustes(lista):
    """Aplica ajustes.csv (Símbolo, Campo, Valor) sobre la lista sin tocar tickers.csv ni el Excel.
    Campos permitidos: Ratio, Vol. Alerta, Link, Precio Excel ARS."""
    if not os.path.exists("ajustes.csv"):
        return lista
    permitidos, por, n = {"Ratio", "Vol. Alerta", "Link", "Precio Excel ARS"}, {m.get("Símbolo"): m for m in lista}, 0
    with open("ajustes.csv", encoding="utf-8") as f:
        for x in csv.DictReader(f):
            m, campo, val = por.get((x.get("Símbolo") or "").strip()), (x.get("Campo") or "").strip(), (x.get("Valor") or "").strip()
            if m is not None and campo in permitidos and val != "":
                m[campo] = val
                n += 1
    print(f"ajustes.csv: {n} ajustes aplicados")
    return lista

def _ratios_memoria(lista):
    """Usa los ratios ya verificados contra el precio de BYMA (ratios_verificados.csv) cuando no hay uno manual: así el ratio
    no cambia de un día al otro según el precio del Excel y sigue disponible si el panel de BYMA falla ese día."""
    if not os.path.exists("ratios_verificados.csv"):
        return lista
    try:
        mem = dict(pd.read_csv("ratios_verificados.csv")[["Símbolo", "Ratio"]].values)
    except Exception:
        return lista
    n = 0
    for m in lista:
        if not str(m.get("Ratio") or "").strip() and m.get("Símbolo") in mem and not str(m.get("Yahoo", "")).endswith(".BA"):
            m["Ratio"], m["Ratio fuente"] = str(int(mem[m["Símbolo"]])), "verificado con BYMA (memoria)"
            n += 1
    print(f"ratios_verificados.csv: {n} ratios tomados de la memoria")
    return lista

def cargar():
    if os.path.exists("tickers.csv"):
        with open("tickers.csv", encoding="utf-8") as f:
            lista = _ratios_memoria(_ajustes(_extras(list(csv.DictReader(f)))))
        fund = {}
        if os.path.exists("fundamentales.csv"):
            with open("fundamentales.csv", encoding="utf-8") as f:
                fund = {x["Yahoo"]: x for x in csv.DictReader(f)}
        for m in lista:
            for k in ("Anual", "1W", "1D", "4H"):          # tus notas manuales del Excel
                m["Nota " + k] = m.pop("Tend. " + k, "")
            for k, v in fund.get(m["Yahoo"], {}).items():  # datos automáticos (semanales)
                if k != "Yahoo" and v not in ("", None):
                    m[k] = v
        return lista
    with open("tickers.txt") as f:
        return [{"Símbolo": s.strip(), "Yahoo": s.strip(), "País": "ARG" if s.strip().endswith(".BA") else "USA"}
                for s in f if s.strip()]

def bajar(lista, periodo="2y", intervalo="1d"):
    """Descarga y devuelve {ticker: DataFrame}; funciona con uno o varios tickers
    (las versiones nuevas de yfinance devuelven columnas de dos niveles incluso con uno)."""
    for k in range(3):
        try:
            datos = yf.download(lista, period=periodo, interval=intervalo, group_by="ticker",
                                auto_adjust=False, progress=False, threads=True)
            break
        except Exception as e:                      # p. ej. «database is locked» del caché de yfinance en descargas en paralelo
            if k == 2:
                raise
            print(f"descarga Yahoo: reintento {k + 1} ({type(e).__name__}: {str(e)[:80]})")
            time.sleep(3 * (k + 1))
    out = {}
    for t in lista:
        d = datos
        if isinstance(d.columns, pd.MultiIndex):
            d = d[t] if t in d.columns.get_level_values(0) else pd.DataFrame()
        out[t] = d
    return out

def referencia(ticker):
    """Serie de cierre de un índice de referencia (SPY, ^MERV). Si Yahoo no la entrega tras 3 intentos devuelve None:
    se omite la fuerza relativa de ese mercado en vez de frenar todo el screener."""
    for k in range(3):
        try:
            d = bajar([ticker])[ticker]
            if not d.empty and "Close" in d and d["Close"].dropna().size > 100:
                return d["Close"].dropna()
        except Exception as e:
            print(f"referencia {ticker}: {type(e).__name__}: {str(e)[:80]}")
        time.sleep(3 * (k + 1))
    print(f"referencia {ticker}: sin datos; no se calcula la fuerza relativa de ese mercado")
    return None

def amplitud(filas):
    """Amplitud del mercado BYMA (solo especies que operan en BYMA): porcentaje sobre sus medias,
    máximos y mínimos de 52 semanas, y rotación por sector. Guarda amplitud.json y suma una fila
    por día a historial_amplitud.csv."""
    base = [r for r in filas if r.get("En BYMA (data912)") != "NO"]

    def seg(rows):
        n = len(rows)
        if not n:
            return None
        pct = lambda f: round(100 * sum(1 for r in rows if f(r)) / n, 1)
        s50, s200 = pct(lambda r: r.get("Sobre SMA50") == 1), pct(lambda r: r.get("Sobre SMA200") == 1)
        reg = "Fuerte" if s50 >= P["amplitud_fuerte"] and s200 >= 50 else "Débil" if s50 <= P["amplitud_debil"] else "Neutro"
        return {"n": n, "sobre_sma50": s50, "sobre_sma200": s200,
                "alcistas": pct(lambda r: r.get("Estado calc") == "ALCISTA"),
                "suben_hoy": pct(lambda r: (r.get("Cambio %") or 0) > 0),
                "maximos_52s": sum(r.get("Máx 52s 5d", 0) for r in rows),
                "minimos_52s": sum(r.get("Mín 52s 5d", 0) for r in rows), "regimen": reg}

    sect = {}
    for r in base:
        k = r.get("Sector") or "Sin dato"
        if k == "Sin dato" and r.get("País") == "ARG" and r.get("Rubro"):
            k = "ARG · " + str(r["Rubro"]).split(" (")[0]            # p. ej. «ARG · Finanzas», «ARG · Energía»
        elif k == "Sin dato" and r.get("Rubro"):
            k = r["Rubro"]
        sect.setdefault(k, []).append(r)
    sectores = []
    for k, rows in sect.items():
        if len(rows) >= 3 and k != "Sin dato":
            f = lambda c: [x[c] for x in rows if isinstance(x.get(c), (int, float)) and not np.isnan(x[c])]
            sectores.append({"sector": k, "n": len(rows),
                             "perf_1m_pct": round(float(np.mean(f("Perf % 1 mes"))), 1) if f("Perf % 1 mes") else None,
                             "fr_3m_pct": round(float(np.mean(f("FR 3m %"))), 1) if f("FR 3m %") else None,
                             "sobre_sma50": round(100 * sum(1 for x in rows if x.get("Sobre SMA50") == 1) / len(rows), 1)})
    sectores.sort(key=lambda x: (x["perf_1m_pct"] is None, -(x["perf_1m_pct"] or 0)))
    hoy = str(pd.Timestamp.today().date())
    out = {"fecha": hoy, "total": seg(base), "cedears": seg([r for r in base if r["País"] == "USA"]),
           "locales": seg([r for r in base if r["País"] == "ARG"]), "sectores": sectores}
    with open("amplitud.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    t = out["total"]
    if t:
        linea = [hoy, t["n"], t["sobre_sma50"], t["sobre_sma200"], t["alcistas"], t["maximos_52s"], t["minimos_52s"], t["regimen"]]
        previo = []
        if os.path.exists("historial_amplitud.csv"):
            with open("historial_amplitud.csv", encoding="utf-8") as f:
                previo = [x.rstrip("\n") for x in f][1:]
        previo = [x for x in previo if not x.startswith(hoy)]
        with open("historial_amplitud.csv", "w", encoding="utf-8") as f:
            f.write("fecha,n,sobre_sma50,sobre_sma200,alcistas,maximos_52s,minimos_52s,regimen\n")
            f.write("\n".join(previo + [",".join(str(x) for x in linea)]) + "\n")
        print(f"Amplitud BYMA ({t['n']} especies): {t['sobre_sma50']}% sobre SMA50, {t['sobre_sma200']}% sobre SMA200 -> {t['regimen']}")

def agregar_largo(filas):
    """Gráficos de 1 mes y 1 año: descarga el historial mensual completo y lo analiza."""
    for i in range(0, len(filas), 25):
        lote = filas[i:i + 25]
        try:
            datos = bajar([r["Yahoo"] for r in lote], "max", "1mo")
        except Exception as e:
            print("mensual:", e)
            continue
        for r in lote:
            try:
                r.update(PT.largo(datos[r["Yahoo"]]))
                if int(r["Cumple"][0]) >= 5 and r.get("S 1Y") == "R":
                    r["Alertas"] = "; ".join(x for x in [r["Alertas"], "Anual aún bajista"] if x)
            except Exception as e:
                print(f"{r['Yahoo']}: sin análisis mensual/anual ({e})")

def _get(url, intentos=4):
    """GET con reintentos. Devuelve (datos, motivo del fallo)."""
    motivo = ""
    for k in range(intentos):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=25) as r:
                return json.load(r), ""
        except urllib.error.HTTPError as e:
            motivo = f"HTTP {e.code}"
            if e.code in (404, 422):          # el ticker no existe en esa fuente: no insistir
                return None, motivo
            time.sleep(2 * (k + 1))
        except Exception as e:
            motivo = type(e).__name__
            time.sleep(2 * (k + 1))
    return None, motivo

MENSAJES_D912 = {}
OHLC_BYMA = {}                       # código -> velas diarias (Open, High, Low, Close, Volume) en pesos, según data912

_CACHE_D912 = {}

def volumen_data912(variantes):
    """Con memoria: la misma especie no se descarga dos veces en una corrida (la usan el parche de precios locales y el volumen)."""
    k = tuple(variantes)
    if k not in _CACHE_D912:
        volumen_data912.ultimo_detalle = ""
        res = _volumen_data912(variantes)
        _CACHE_D912[k] = (res, getattr(volumen_data912, "ultimo_detalle", ""))
    res, det = _CACHE_D912[k]
    volumen_data912.ultimo_detalle = det
    return res

def _volumen_data912(variantes):
    """Volumen diario de la especie en BYMA según data912.com (gratis, sin clave, ~2 h de demora).
    Prueba varios nombres del mismo ticker. Devuelve (serie o None, motivo si falló, código usado)."""
    motivos, detalle = [], []
    for sim in variantes:
        for tipo in ("cedears", "stocks"):
            d, m = _get(f"https://data912.com/historical/{tipo}/{sim}")
            time.sleep(0.25)
            if isinstance(d, dict):
                # data912 a veces responde un objeto: si trae una lista de velas se usa; si no, se guarda el mensaje para diagnosticar
                lst = next((x for x in d.values() if isinstance(x, list) and x and isinstance(x[0], dict)), None)
                if lst is not None:
                    d = lst
                else:
                    msg = json.dumps(d, ensure_ascii=False)[:70]
                    MENSAJES_D912[msg] = MENSAJES_D912.get(msg, 0) + 1
                    motivos.append("data912 no tiene historial de este ticker" if "no tengo" in msg.lower() else "respuesta no es una lista")
                    detalle.append(f"{tipo}/{sim}: {msg}")
                    continue
            if isinstance(d, list) and d:
                df = pd.DataFrame(d)
                if not {"date", "v"} <= set(df.columns):
                    motivos.append("sin campos date/v")
                    detalle.append(f"{tipo}/{sim}: campos {','.join(map(str, df.columns))[:30]}")
                elif len(df) < 60:
                    motivos.append(f"solo {len(df)} filas")
                    detalle.append(f"{tipo}/{sim}: {len(df)} filas")
                else:
                    df["date"] = pd.to_datetime(df["date"])
                    df = df.sort_values("date").set_index("date")
                    if {"o", "h", "l", "c"} <= set(df.columns):
                        OHLC_BYMA[sim] = df[["o", "h", "l", "c", "v"]].astype(float).rename(
                            columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
                    return df["v"].astype(float), "", sim
            else:
                motivos.append(m or "respuesta vacía")
                detalle.append(f"{tipo}/{sim}: {m or ('vacía' if isinstance(d, list) else type(d).__name__)}")
    volumen_data912.ultimo_detalle = " | ".join(detalle)[:420]      # para el diagnóstico (columna «Detalle data912»)
    return None, " / ".join(dict.fromkeys(motivos))[:90], ""

def parchar_ultimas_ruedas(d, sim):
    """Yahoo (.BA) a veces llega una rueda atrasado: el precio de una local queda en el cierre anterior. Si data912 tiene ruedas MÁS
    NUEVAS que la última de Yahoo se agregan al final de la serie. El historial de Yahoo (ajustado por splits) no se toca. Solo se
    parcha si en las ruedas en común los cierres y los volúmenes son compatibles; si no (split, otra escala) se deja como está.
    Devuelve (serie, nota)."""
    s = OHLC_BYMA.get(sim)
    if d is None or d.empty or s is None or "Close" not in d:
        return d, ""
    y = d.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if len(y) < 30:
        return d, ""
    y.index = pd.DatetimeIndex(y.index).tz_localize(None).normalize() if getattr(y.index, "tz", None) is not None else pd.DatetimeIndex(y.index).normalize()
    y = y[~y.index.duplicated(keep="last")]
    s = s[~s.index.duplicated(keep="last")].copy()
    s.index = pd.DatetimeIndex(s.index).normalize()
    nuevas = s[s.index > y.index[-1]]
    if nuevas.empty:
        return d, "Yahoo al día"
    comun = s.index.intersection(y.index)[-10:]
    if len(comun) < 5:
        return d, "sin ruedas en común para comparar: no se parcha"
    dc = float((s.loc[comun, "Close"] / y.loc[comun, "Close"] - 1).abs().median())
    if dc > 0.03:
        return d, f"no se parcha: los cierres difieren {dc:.0%} (posible split o ajuste)"
    yv = y.loc[comun, "Volume"].replace(0, np.nan)
    rv = float((s.loc[comun, "Volume"] / yv).median()) if yv.notna().sum() >= 3 else np.nan
    extra = ""
    if not (rv == rv and 0.5 <= rv <= 2.0):
        # los precios coinciden pero el volumen de Yahoo no es confiable (p. ej. RICH: 96 por día en Yahoo contra 7.700 en BYMA):
        # se usa el volumen de data912 donde lo hay y el de Yahoo, reescalado con la relación mediana, antes de esa fecha
        todas = s.index.intersection(y.index)
        rel = (s.loc[todas, "Volume"] / y.loc[todas, "Volume"].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).dropna()
        if len(rel) < 20 or not float(rel.median()) > 0:
            return d, "no se parcha: el volumen de data912 no es comparable con el de Yahoo"
        k = float(rel.median())
        y["Volume"] = y["Volume"].astype(float)
        y.loc[todas, "Volume"] = s.loc[todas, "Volume"].astype(float).values
        y.loc[y.index < s.index[0], "Volume"] = y.loc[y.index < s.index[0], "Volume"] * k
        extra = f"; volumen de Yahoo no confiable: se usó el de data912 (x{k:.0f} antes de {s.index[0].date()})"
    add = nuevas[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    if "Adj Close" in y.columns:
        add["Adj Close"] = add["Close"]
    add = add.reindex(columns=y.columns)
    out = pd.concat([y, add])
    return out, f"Yahoo + {len(add)} rueda(s) de data912 ({', '.join(str(x.date()) for x in add.index)}){extra}"

PANEL_VOL = {}
PANEL_PX = {}
DOLAR_USADO = None

def _hoy():
    return pd.Timestamp.today().normalize()

def panel_data912():
    """Símbolos que cotizan hoy en BYMA según data912.com (CEDEARs y acciones locales). También deja en PANEL_VOL
    el volumen del día de cada especie (campo v), que se guarda para armar un historial propio."""
    simbolos = {}
    PANEL_VOL.clear()
    PANEL_PX.clear()
    for ruta in ("arg_cedears", "arg_stocks"):
        d = _json(f"https://data912.com/live/{ruta}")
        if isinstance(d, list) and d and isinstance(d[0], dict):
            print(f"Campos del panel {ruta}:", list(d[0])[:12])
        for x in d if isinstance(d, list) else []:
            if isinstance(x, dict) and (x.get("symbol") or x.get("ticker")):
                cod = str(x.get("symbol") or x.get("ticker"))
                simbolos[cod.upper()] = cod
                try:
                    if float(x.get("v") or 0) > 0:
                        PANEL_VOL[cod.upper()] = float(x["v"])
                except (TypeError, ValueError):
                    pass
                try:
                    if float(x.get("c") or 0) > 0:
                        PANEL_PX[cod.upper()] = float(x["c"])            # precio de cierre en pesos de la especie en BYMA
                except (TypeError, ValueError):
                    pass
    ok = len(simbolos) >= P["panel_min_simbolos"]
    print(f"Panel BYMA en data912: {len(simbolos)} símbolos" + ("" if ok else " (insuficiente: no se usa)"))
    return simbolos if ok else None

ARCH_VOL = "historial_volumen.csv"

COLS_HIST = ["fecha", "yahoo", "simbolo", "volumen", "fuente", "apertura", "maximo", "minimo", "cierre"]

def _vol_propio_cargar():
    """Historial propio de BYMA (fecha, yahoo, simbolo, volumen, fuente y, cuando hay, apertura/máximo/mínimo/cierre en pesos)."""
    try:
        d = pd.read_csv(ARCH_VOL)
        d["fecha"] = pd.to_datetime(d["fecha"]).dt.normalize()
        for c in COLS_HIST:
            if c not in d:
                d[c] = np.nan
        return _corregir_panel_previo(d.dropna(subset=["fecha", "yahoo", "volumen"])[COLS_HIST])
    except Exception:
        return pd.DataFrame(columns=COLS_HIST)

def _fecha_panel(series, panel_hoy):
    """Fecha de la rueda que trae el panel en vivo. Si coincide exacto con la última rueda de las series de data912/Yahoo,
    es esa fecha (el panel puede traer la rueda anterior si se corre de madrugada o antes de que abra el mercado);
    si no hay coincidencias, es hoy (o el último día hábil)."""
    cuenta = {}
    for y, (v, fuente) in series.items():
        if fuente in ("data912", "Yahoo") and y in panel_hoy and len(v) and abs(float(v.iloc[-1]) - panel_hoy[y]) < 1e-9:
            d = pd.Timestamp(v.index[-1]).normalize()
            cuenta[d] = cuenta.get(d, 0) + 1
    if cuenta and max(cuenta.values()) >= min(5, len(panel_hoy)):
        return max(cuenta, key=cuenta.get)
    d = _hoy()
    while d.weekday() >= 5:
        d -= pd.Timedelta(days=1)
    return d

def _corregir_panel_previo(d):
    """Arregla una carga anterior que sellaba el panel con la fecha de la corrida: si el último panel guardado coincide
    (casi todo) con la última rueda de las series de una fecha anterior, se le pone esa fecha."""
    p = d[d["fuente"] == "panel"]
    if p.empty:
        return d
    ult = p["fecha"].max()
    s = d[(d["fuente"] != "panel") & (d["fecha"] < ult)].sort_values("fecha").groupby("yahoo").tail(1).set_index("yahoo")
    j = p[p["fecha"] == ult].set_index("yahoo").join(s[["fecha", "volumen"]].rename(columns={"fecha": "f2", "volumen": "v2"}), how="inner")
    if len(j) < 20 or (abs(j["volumen"] - j["v2"]) < 1e-9).mean() < 0.9:
        return d
    d.loc[(d["fuente"] == "panel") & (d["fecha"] == ult), "fecha"] = j["f2"].mode()[0]
    return d

def _panel_es_nuevo(prop, panel_hoy, fecha):
    """False si el panel trae lo mismo que el último día guardado (feriado o fin de semana): no se guarda dos veces."""
    g = prop[prop["fuente"] == "panel"]
    if g.empty or not panel_hoy:
        return bool(panel_hoy)
    ult = g["fecha"].max()
    if (g["fecha"] == fecha).any():
        return True                                          # misma rueda: se reemplaza
    if fecha < ult:
        return False                                         # una rueda más vieja que la última guardada
    previo = g[g["fecha"] == ult].set_index("yahoo")["volumen"]
    comunes = [k for k in panel_hoy if k in previo.index]
    if not comunes:
        return True
    iguales = sum(1 for k in comunes if abs(previo[k] - panel_hoy[k]) < 1e-9) / len(comunes)
    return iguales < 0.9

def _vol_propio_guardar(prop, filas, series, panel_hoy, nuevo, fecha_p, sospechosos=frozenset(), series_ohlc=None, panel_px=None):
    """Agrega al historial propio: el volumen y el precio de cierre del panel de hoy, y las últimas ruedas de cada serie
    obtenida (data912/Yahoo) con sus precios en pesos. Las ruedas repetidas se reemplazan (queda la versión más reciente
    de la fuente) y así se ve si una fuente corrige datos."""
    series_ohlc, panel_px = series_ohlc or {}, panel_px or {}
    add = []
    sims = {r["Yahoo"]: r.get("Símbolo", "") for r in filas}
    if nuevo:
        for y, v in panel_hoy.items():
            if v and v > 0 and y not in sospechosos:
                add.append({"fecha": fecha_p, "yahoo": y, "simbolo": sims.get(y, ""), "volumen": v, "fuente": "panel", "cierre": panel_px.get(y)})
    nb = int(P.get("byma_hist_ruedas", 10))
    for y, (v, fuente) in series.items():
        if fuente in ("data912", "Yahoo") and len(v) and y not in sospechosos:
            ohlc = series_ohlc.get(y)
            for ts, vol in v.iloc[-nb:].items():
                f = {"fecha": pd.Timestamp(ts).normalize(), "yahoo": y, "simbolo": sims.get(y, ""), "volumen": float(vol), "fuente": fuente}
                if ohlc is not None and ts in ohlc.index:
                    row = ohlc.loc[ts]
                    row = row.iloc[-1] if isinstance(row, pd.DataFrame) else row
                    f.update({"apertura": row["Open"], "maximo": row["High"], "minimo": row["Low"], "cierre": row["Close"]})
                add.append(f)
    d = pd.concat([prop, pd.DataFrame(add, columns=COLS_HIST)], ignore_index=True)[COLS_HIST]
    d["fecha"] = pd.to_datetime(d["fecha"]).dt.normalize()
    d = d.drop_duplicates(["fecha", "yahoo", "fuente"], keep="last")
    d = d[d["fecha"] >= _hoy() - pd.Timedelta(days=800)].sort_values(["fecha", "yahoo", "fuente"])
    d.assign(fecha=d["fecha"].dt.strftime("%Y-%m-%d")).to_csv(ARCH_VOL, index=False)
    g = d[d["fuente"] == "panel"]
    print(f"Historial propio de volumen: {len(d)} filas | {g['yahoo'].nunique()} especies con panel | "
          f"{g['fecha'].nunique()} días de panel | hoy: {'guardado' if nuevo else 'no guardado (panel sin cambios o vacío)'}")

def _alertas_historicas(v, dias, xs, ventana=60):
    """Días de las últimas `ventana` ruedas en que el volumen fue xs veces o más su promedio de las `dias` ruedas previas.
    Sirve para contrastar con el gráfico: cada fecha de alerta se puede ver en TradingView."""
    prom = v.rolling(dias, min_periods=60).mean().shift(1)
    x = (v / prom).replace([np.inf, -np.inf], np.nan).iloc[-ventana:]
    al = x[x >= xs].dropna()
    txt = "; ".join(f"{pd.Timestamp(d).date()} ({val:.1f}x)" for d, val in al.items())
    mx = x.max()
    return len(al), txt, (float(mx) if pd.notna(mx) else np.nan), (str(pd.Timestamp(x.idxmax()).date()) if pd.notna(mx) else "")

_FX = re.compile(r"(\d{4}-\d{2}-\d{2}) \(([\d.]+)x\)")

def _sigue_ee_uu(txt_ee, txt_byma, idx_byma):
    """¿Los picos de volumen de compra de EE. UU. se reflejaron después en BYMA? Para cada pico (últimas 60 ruedas) busca una alerta
    de BYMA en las `vol_ee_uu_sigue_ruedas` ruedas siguientes. Es un dato descriptivo, no una predicción."""
    pe = [(pd.Timestamp(a), float(b)) for a, b in _FX.findall(str(txt_ee))]
    pb = [pd.Timestamp(a) for a, _ in _FX.findall(str(txt_byma))]
    if not pe:
        return "", ""
    k = int(P["vol_ee_uu_sigue_ruedas"])
    idx = pd.DatetimeIndex(idx_byma).normalize()
    def pos(d):
        return int(idx.searchsorted(d))
    hechos = 0
    for d, _ in pe:
        p0 = pos(d)
        if any(p0 <= pos(b) <= p0 + k for b in pb):
            hechos += 1
    d, x = pe[-1]
    p0, hoy = pos(d), len(idx) - 1
    sig = [b for b in pb if p0 <= pos(b) <= p0 + k]
    if sig:
        ultimo = f"Último pico EE. UU. {d.date()} ({x:.1f}x): BYMA lo siguió el {sig[0].date()} ({pos(sig[0]) - p0} ruedas después)"
    elif hoy - p0 < k:
        ultimo = f"Último pico EE. UU. {d.date()} ({x:.1f}x): BYMA aún no lo reflejó ({hoy - p0} ruedas)"
    else:
        ultimo = f"Último pico EE. UU. {d.date()} ({x:.1f}x): BYMA no tuvo alerta en las {k} ruedas siguientes"
    return ultimo, f"{hechos} de {len(pe)}"

def cond6_byma(filas, series_ohlc):
    """La condición «Volumen de compra» de un CEDEAR se evalúa con el volumen y las velas del propio CEDEAR en BYMA (pesos), en la
    misma ventana de fechas que usó el análisis del activo de EE. UU. Sin serie BYMA válida se mantiene el volumen de EE. UU."""
    cambios = 0
    for r in filas:
        if r.get("País") != "USA":
            continue
        r["Vol rel máx EE. UU."] = r.get("Vol rel máx", "")
        d = series_ohlc.get(r["Yahoo"])
        if P.get("cond6_fuente") != "byma" or d is None or not r.get("Vol ventana ini"):
            continue
        d = d[["Open", "Close", "Volume"]].astype(float)
        d = d[(d[["Open", "Close"]] > 0).all(axis=1)].dropna()
        d = d[~d.index.duplicated(keep="last")].sort_index()
        if len(d) < 60 or d["Volume"].iloc[-60:].sum() <= 0:
            continue
        mov = float((d["Volume"] * d["Close"]).iloc[-63:].mean())          # pesos operados por día (3 meses)
        if mov < float(P["vol_ars_min_cedear"]):
            r["Vol rel máx fuente"] = "EE. UU. (CEDEAR poco líquido en BYMA)"      # con tan poco volumen un múltiplo alto es ruido
            continue
        ini, fin = pd.Timestamp(r["Vol ventana ini"]), pd.Timestamp(r["Vol ventana fin"])
        x = (d["Volume"] / d["Volume"].rolling(20).mean().shift(1)).replace([np.inf, -np.inf], np.nan)
        en = (d.index >= ini) & (d.index <= fin)
        if en.sum() < 3:
            continue
        mxb = x[en & (d["Close"] > d["Open"]).values].dropna()
        mxb = float(mxb.max()) if len(mxb) else 0.0
        af = P["amarillo_factor"]
        faltan = [f for f in str(r.get("Faltan", "")).split("; ") if f]
        ok = mxb >= P["vol_x_min"]
        if ok and "Volumen de compra" in faltan:
            faltan.remove("Volumen de compra")
        elif not ok and "Volumen de compra" not in faltan:
            faltan = [f for f in NOMBRES if f in faltan or f == "Volumen de compra"]
        cumple = 7 - len(faltan)
        geo, antes = r.get("Geometría señal", ""), r.get("Señal")
        senal = ("CUMPLIÓ TODO · DESCARTADO" if cumple == 7 and geo == "DESC" else "POTENCIAL ALTO" if cumple == 7 and geo == "PA"
                 else "EN SEGUIMIENTO" if cumple >= 4 else "—")
        al = [a for a in str(r.get("Alertas", "")).split("; ") if a and a not in ("Semanal aún bajista", "Doble techo (M) confirmado", "Tendencia débil/rota (Minervini)")]
        if cumple >= 5 and r.get("S 1W") == "R":
            al.append("Semanal aún bajista")
        if cumple >= 5 and any("M bajista (confirmada)" in str(r.get(k, "")) for k in ("Patrón 1D", "Patrón 1W")):
            al.append("Doble techo (M) confirmado")
        if cumple >= 5 and r.get("Minervini etiqueta") == "Débil / roto":
            al.append("Tendencia débil/rota (Minervini)")
        if (r.get("Cumple"), antes) != (f"{cumple}/7", senal):
            cambios += 1
        fd = [t for t in str(r.get("Falta detalle", "")).split(" | ") if t and not t.startswith("Volumen de compra") and t != "Cumple las 7 condiciones"]
        if not ok:
            ant = x[(d.index < ini) & (d.index >= ini - pd.Timedelta(days=90)) & (d["Close"] > d["Open"]).values].dropna()
            tv = "Volumen de compra: %.1fx en la ventana analizada, volumen del CEDEAR en BYMA (pide ≥%.0fx en vela alcista)" % (mxb, P["vol_x_min"])
            if len(ant) and float(ant.max()) >= P["vol_x_min"]:
                tv += "; hubo %.1fx el %s pero fuera de la ventana (empieza %d ruedas antes del gap)" % (float(ant.max()), ant.idxmax().date(), int(P["vol_antes_ruedas"]))
            fd.insert(min(len(fd), sum(1 for f in fd if f.split(":")[0] in NOMBRES[:5])), tv)
        r["Falta detalle"] = " | ".join(fd) if fd else "Cumple las 7 condiciones"
        r.update({"Vol rel máx": mxb, "Vol rel máx fuente": "BYMA (CEDEAR)", "S Vol": "V" if ok else "A" if mxb >= P["vol_x_min"] * af else "R",
                  "Faltan": "; ".join(faltan), "Cumple": f"{cumple}/7", "Señal": senal, "Alertas": "; ".join(al)})
    print(f"Condición 6 con volumen BYMA: {sum(1 for r in filas if r.get('Vol rel máx fuente') == 'BYMA (CEDEAR)')} CEDEARs | resto con respaldo EE. UU. | filas cuyo resultado cambió: {cambios}")

def verificar_precios(filas, panel_px):
    """Contrasta el precio en pesos calculado (precio de EE. UU. x dólar / ratio) con el precio real de BYMA del panel.
    La diferencia se mide contra la del mercado en conjunto (mediana), para no confundir una diferencia de dólar con un
    ratio mal cargado. Si el ratio fue ESTIMADO (no manual) y el precio real indica otro entero, se corrige solo y se
    recuerda en ratios_verificados.csv. Un ratio manual nunca se cambia: solo se sugiere en ajustes_sugeridos.csv."""
    tol = float(P["precio_ars_tol_pct"]) / 100
    difs = []
    for r in filas:
        for c in ("Precio BYMA ARS (panel)", "Dif precio ARS %", "Dif vs mercado %", "Ratio inferido", "Precio ARS verificado"):
            r[c] = ""
        px = panel_px.get(r["Yahoo"])
        if not px:
            continue
        r["Precio BYMA ARS (panel)"] = px
        calc = _num(r.get("Precio")) if r.get("País") == "ARG" else _num(r.get("Precio ARS"))
        if calc:
            r["Dif precio ARS %"] = (calc / px - 1) * 100
            if r.get("País") == "USA" and _num(r.get("Ratio")):
                difs.append(calc / px - 1)
    base = float(np.median(difs)) if len(difs) >= 10 else 0.0
    confirmados = {}
    for r in filas:
        d = _num(r.get("Dif precio ARS %"))
        if d is None:
            continue
        rel = (1 + d / 100) / (1 + base) - 1                      # diferencia respecto de lo que muestra el mercado en conjunto
        r["Dif vs mercado %"] = rel * 100
        r["Precio ARS verificado"] = "SÍ" if abs(rel) <= tol else "NO"
        usado = _num(r.get("Ratio"))
        if r.get("País") != "USA" or not usado:
            continue
        crudo = usado * (1 + rel)                                  # ratio que explicaría el precio real
        ent = round(crudo)
        r["Ratio inferido"] = int(ent) if (ent >= 1 and abs(ent / crudo - 1) <= 0.01) else round(crudo, 1)
        if r["Precio ARS verificado"] == "SÍ":
            confirmados[r["Símbolo"]] = int(usado)
        elif isinstance(r["Ratio inferido"], int) and r["Ratio inferido"] != int(usado) and not str(r.get("Ratio fuente", "")).startswith("manual"):
            nuevo_ratio = r["Ratio inferido"]
            r["Ratio fuente"] = f"inferido del precio BYMA (antes {int(usado)})"
            r["Ratio"] = nuevo_ratio
            if DOLAR_USADO and _num(r.get("Precio")):
                r["Precio ARS"] = _num(r["Precio"]) * DOLAR_USADO / nuevo_ratio
                r["Dif precio ARS %"] = (r["Precio ARS"] / r["Precio BYMA ARS (panel)"] - 1) * 100
                r["Dif vs mercado %"] = ((1 + r["Dif precio ARS %"] / 100) / (1 + base) - 1) * 100
                r["Precio ARS verificado"] = "SÍ" if abs(r["Dif vs mercado %"]) <= tol * 100 else "NO"
            if _num(r.get("Unidades (EE. UU.)")):
                r["CEDEARs a comprar"] = int(_num(r["Unidades (EE. UU.)"]) * nuevo_ratio)
            if r["Precio ARS verificado"] == "SÍ":
                confirmados[r["Símbolo"]] = nuevo_ratio
    if confirmados:
        previo = {}
        if os.path.exists("ratios_verificados.csv"):
            try:
                previo = dict(pd.read_csv("ratios_verificados.csv")[["Símbolo", "Ratio"]].values)
            except Exception:
                previo = {}
        previo.update(confirmados)
        pd.DataFrame({"Símbolo": list(previo), "Ratio": [int(v) for v in previo.values()]}).sort_values("Símbolo").to_csv("ratios_verificados.csv", index=False)
    print(f"Precios en pesos: diferencia base del mercado {base * 100:+.2f}% (dólar de referencia contra el que implica BYMA) | ratios confirmados {len(confirmados)}")

CAMPOS_BYMA = {"Cumple": "BYMA Cumple", "Faltan": "BYMA Faltan", "Señal": "BYMA Señal", "Est. estado": "BYMA Est. estado",
               "Minervini etiqueta": "BYMA Minervini", "Estado calc": "BYMA Estado", "FVG tipo": "BYMA FVG tipo",
               "FVG estado": "BYMA FVG estado", "FVG tamaño %": "BYMA FVG tamaño %", "Vol rel máx": "BYMA Vol máx x",
               "S Vol": "BYMA S Vol", "S Liq": "BYMA S Liq", "Piso multi-factor": "BYMA Piso multi-factor",
               "Techo 1 nivel": "BYMA Techo 1 nivel", "Techo 1 motivo": "BYMA Techo 1 motivo"}

def analisis_byma(filas, series_ohlc):
    """Corre el mismo análisis sobre la serie BYMA en pesos (precio y volumen del CEDEAR) para ver si coincide con el
    análisis sobre el activo de EE. UU. Las diferencias se informan, no se corrigen. Las locales ya se analizan en BYMA."""
    for r in filas:
        for c in list(CAMPOS_BYMA.values()) + ["BYMA Filas", "BYMA Última fecha", "BYMA Coincide", "BYMA Difiere en", "BYMA Serie"]:
            r[c] = ""
        if r.get("País") == "ARG":
            r["BYMA Serie"] = "La serie analizada ya es BYMA"
            continue
        d = series_ohlc.get(r["Yahoo"])
        if d is None:
            r["BYMA Serie"] = "Sin serie BYMA con precios"
            continue
        d = d[["Open", "High", "Low", "Close", "Volume"]].astype(float)
        d = d[(d[["Open", "High", "Low", "Close"]] > 0).all(axis=1)].dropna()
        d = d[~d.index.duplicated(keep="last")].sort_index()
        if len(d) < 220:
            r["BYMA Serie"] = f"Serie BYMA corta ({len(d)} ruedas)"
            continue
        meta2 = {"Símbolo": r["Símbolo"], "Yahoo": r["Yahoo"] + ".BA", "País": r["País"], "Link": ""}
        guardado = P["vol_ars_min"]
        P["vol_ars_min"] = P["vol_ars_min_cedear"]                  # liquidez mínima propia de un CEDEAR en BYMA (en pesos)
        try:
            x = analizar(d, meta2, None, None, con_patrones=False)
        except Exception as e:
            r["BYMA Serie"] = f"Error al analizar la serie BYMA ({type(e).__name__})"
            continue
        finally:
            P["vol_ars_min"] = guardado
        if not x:
            r["BYMA Serie"] = "Sin resultado en la serie BYMA"
            continue
        for k, nombre in CAMPOS_BYMA.items():
            r[nombre] = x.get(k, "")
        r["BYMA Serie"] = "BYMA en pesos (data912/Yahoo .BA)"
        r["BYMA Filas"], r["BYMA Última fecha"] = len(d), str(pd.Timestamp(d.index[-1]).date())
        a, b = set(filter(None, str(r.get("Faltan", "")).split("; "))), set(filter(None, str(x.get("Faltan", "")).split("; ")))
        dif = abs(int(str(x["Cumple"])[0]) - int(str(r.get("Cumple", "0/7"))[0]))
        r["BYMA Difiere en"] = "; ".join(sorted(a ^ b))
        alto_a, alto_b = r.get("Señal") == "POTENCIAL ALTO", x.get("Señal") == "POTENCIAL ALTO"
        r["BYMA Coincide"] = "Sí" if (dif <= 1 and alto_a == alto_b) else "No"

def vol_byma(filas):
    """Alerta de volumen en BYMA: volumen del día mayor a X veces (por defecto 4) su volumen normal
    (promedio de los últimos 252 días). Fuente principal: data912.com; respaldo: Yahoo (.BA)."""
    xs, dias = float(P["vol_alerta_x"]), int(P["vol_base_dias"])
    series, pend, motivos, usados, detalles, en_panel, panel_hoy = {}, [], {}, {}, {}, {}, {}
    sospechosos = set()
    series_ohlc, panel_px_hoy = {}, {}
    panel = panel_data912()
    propios = {x.get("Símbolo") for x in filas}
    for r in filas:
        sim = r["Yahoo"][:-3] if r["Yahoo"].endswith(".BA") else r.get("Símbolo", r["Yahoo"])
        var = [sim, sim.replace(".", ""), r["Yahoo"].replace("-", "").replace(".BA", "")]
        alias = re.search(r"BCBA(?:%3A|:|-)([A-Z0-9.]+)", r.get("Link") or "")
        if alias and alias.group(1) not in propios:      # p. ej. DIS -> DISN; si el enlace apunta a otro ticker de tu lista, se ignora
            var.append(alias.group(1))
        var = list(dict.fromkeys(var))
        cod = next((panel[x.upper()] for x in var if panel and x.upper() in panel), None)
        en_panel[r["Yahoo"]] = (None if panel is None else cod is not None)
        if cod and cod.upper() in PANEL_VOL:
            panel_hoy[r["Yahoo"]] = PANEL_VOL[cod.upper()]
        if cod and cod.upper() in PANEL_PX:
            panel_px_hoy[r["Yahoo"]] = PANEL_PX[cod.upper()]
        forzar_yahoo = sim.upper() in {str(x).upper() for x in P.get("vol_solo_yahoo", [])}
        en = True if panel is None else cod is not None
        if cod:
            var = [cod] + [x for x in var if x != cod]
        volumen_data912.ultimo_detalle = ""
        if forzar_yahoo:
            v, motivo, usado = None, "forzado a Yahoo por parámetro (split reciente)", ""
        else:
            v, motivo, usado = volumen_data912(var) if en else (None, "no figura en el panel de BYMA de data912", "")
        detalles[r["Yahoo"]] = volumen_data912.ultimo_detalle
        if v is not None:
            usados[r["Yahoo"]] = usado
            series[r["Yahoo"]] = (v, "data912")
            if usado in OHLC_BYMA:
                series_ohlc[r["Yahoo"]] = OHLC_BYMA[usado]
        else:
            motivos[r["Yahoo"]] = motivo
            pend.append((r, [x + ".BA" for x in var]))
    codigos = list(dict.fromkeys(c for _, cs in pend for c in cs))
    yahoo = {}
    for i in range(0, len(codigos), 25):
        try:
            yahoo.update(bajar(codigos[i:i + 25], "2y"))
        except Exception as e:
            print("volumen Yahoo:", e)
    for r, cs in pend:
        for c in cs:
            d = yahoo.get(c)
            if d is not None and not d.empty and "Volume" in d and d["Volume"].dropna().size >= 60:
                series[r["Yahoo"]] = (d["Volume"].dropna().astype(float), "Yahoo")
                usados[r["Yahoo"]] = c
                if {"Open", "High", "Low", "Close"} <= set(d.columns):
                    dd = d.dropna(subset=["Close"]).copy()
                    dd.index = pd.to_datetime(dd.index).tz_localize(None) if getattr(dd.index, "tz", None) else pd.to_datetime(dd.index)
                    series_ohlc[r["Yahoo"]] = dd[["Open", "High", "Low", "Close", "Volume"]].astype(float)
                break
    # historial propio: para las especies sin ninguna serie, se usa el volumen del panel guardado día a día
    prop = _vol_propio_cargar()
    fecha_p = _fecha_panel(series, panel_hoy)
    nuevo = _panel_es_nuevo(prop, panel_hoy, fecha_p)
    minimo = int(P["vol_propio_min_dias"])
    for r in filas:
        y = r["Yahoo"]
        if y in series:
            continue
        s = prop[(prop["yahoo"] == y) & (prop["fuente"] == "panel")].set_index("fecha")["volumen"] if len(prop) else pd.Series(dtype=float)
        if nuevo and y in panel_hoy:
            s = pd.concat([s, pd.Series({fecha_p: panel_hoy[y]})])
        s = s[~s.index.duplicated(keep="last")].sort_index().astype(float)
        if len(s) >= minimo + 1:
            series[y] = (s, "Propio")
            usados[y] = "panel"
    n = {"data912": 0, "Yahoo": 0, "Propio": 0}
    for v in series.values():
        n[v[1]] += 1
    razones = {}
    for r, _ in pend:
        k = motivos.get(r["Yahoo"], "") if r["Yahoo"] not in series else ""
        if k:
            razones[k] = razones.get(k, 0) + 1
    print(f"Volumen BYMA: data912 {n['data912']} | Yahoo {n['Yahoo']} | historial propio {n['Propio']} | sin datos {len(filas) - len(series)}")
    for r in filas:
        r["Código volumen"] = usados.get(r["Yahoo"], "")
        fuente_v = series[r["Yahoo"]][1] if r["Yahoo"] in series else None
        r["Cobertura volumen"] = {"data912": "data912", "Yahoo": "Yahoo .BA (respaldo)", "Propio": "Historial propio"}.get(fuente_v, "Sin datos")
        # «En BYMA (data912)»: SÍ solo si data912 entregó historial útil; SOLO PANEL = figura en el panel en vivo pero sin historial
        if en_panel[r["Yahoo"]] is not None:
            r["En BYMA (data912)"] = "SÍ" if fuente_v == "data912" else ("SOLO PANEL" if en_panel[r["Yahoo"]] else "NO")
        r["Detalle data912"] = detalles.get(r["Yahoo"], "") if fuente_v != "data912" else ""
    cob = {}
    for r in filas:
        cob[r["Cobertura volumen"]] = cob.get(r["Cobertura volumen"], 0) + 1
    solo = sum(1 for r in filas if r.get("En BYMA (data912)") == "SOLO PANEL")
    print(f"Cobertura de volumen: {cob} | figuran en el panel pero data912 no dio historial: {solo}")
    for r in [x for x in filas if x.get("Detalle data912")][:5]:
        print(f"  diagnóstico data912 {r['Símbolo']}: {r['Detalle data912']}")
    print("Motivos de fallo de data912 (sin datos en ninguna fuente):", razones)
    print("Mensajes que devuelve data912 (los más frecuentes):", sorted(MENSAJES_D912.items(), key=lambda x: -x[1])[:4])
    hoy_f = _hoy()
    for r in filas:
        try:
            v, fuente = series[r["Yahoo"]]
            hoy = v.iloc[-1]
            base = v.iloc[-(dias + 1):-1]
            prom = base.median() if P["vol_base"] == "mediana" else base.mean()
            if not prom or np.isnan(prom):
                continue
            try:
                excel = float(r.get("Vol. Alerta") or 0)
            except ValueError:
                excel = 0.0
            sub = _num(r.get("Vol subyacente prom 12m"))
            if r.get("País") == "USA" and sub and prom / sub > float(P["vol_ratio_max"]):
                sospechosos.add(r["Yahoo"])             # un CEDEAR en BYMA mueve una fracción mínima del volumen de EE. UU.
                r.update({"Fuente volumen": f"{fuente} (SOSPECHOSO: escala de EE. UU.)", "Cobertura volumen": "Sospechoso (escala de EE. UU.)",
                          "Fecha volumen": str(pd.Timestamp(v.index[-1]).date()), "Alerta volumen": "", "Mercado volumen": "",
                          "Motivo volumen": f"El volumen «BYMA» promedio ({prom:,.0f}) equivale a {prom / sub:.0%} del volumen de EE. UU. ({sub:,.0f}): se descarta para no mezclar mercados"})
                continue
            # el Excel es manual: si tiene escala de EE. UU. (20 veces o más que el umbral calculado) no se usa
            umbral = excel if (P["vol_alerta_fuente"] == "excel" and excel and excel < 20 * prom * xs) else prom * xs
            fecha = v.index[-1]
            vigente = (hoy_f - fecha.normalize()).days <= 4
            n5 = int((v.iloc[-5:] > umbral).sum())
            r.update({"Vol BYMA hoy": hoy, "Vol BYMA prom 12m": prom, "Vol BYMA x prom": hoy / prom,
                      "Vol Alerta calc": prom * xs,
                      "Dif Vol Alerta %": (prom * xs / excel - 1) * 100 if excel else "",
                      "Días alerta 5r": n5, "Fecha volumen": str(fecha.date()),
                      "Mercado volumen": "BYMA (local)" if r.get("País") == "ARG" else "BYMA (CEDEAR)",
                      "Fuente volumen": fuente + ("" if vigente else " (desactualizado)"),
                      "Alerta volumen": "SÍ" if (hoy > umbral and vigente) else "",
                      "Motivo volumen": ("data912: " + motivos.get(r["Yahoo"], "")) if fuente == "Yahoo" else
                                  (f"Historial propio de {len(v)} días: se vuelve más confiable con el tiempo" if fuente == "Propio" else "")})
            na, txt, mx, fmx = _alertas_historicas(v, dias, xs)
            r.update({"Alertas BYMA 60r (n)": na, "Alertas BYMA 60r (fechas)": txt, "Máx x BYMA 60r": mx, "Fecha máx x BYMA 60r": fmx})
            r["EE. UU. → BYMA"], r["EE. UU. → BYMA (seguidos)"] = _sigue_ee_uu(r.get("EE. UU. alertas 60r (fechas)", ""), txt, v.index)
            if hoy > umbral and vigente:
                msg = f"Volumen BYMA {hoy:,.0f} = {hoy / prom:.1f}x su promedio ({prom:,.0f}); supera {xs:g}x"
            elif n5 and vigente:
                msg = f"Volumen BYMA superó {xs:g}x su promedio en {n5} de las últimas 5 ruedas"
            else:
                msg = ""
            r["Alertas"] = "; ".join(x for x in [r["Alertas"], msg] if x)
        except KeyError:
            r["Fuente volumen"] = "—"
            r["Motivo volumen"] = motivos.get(r["Yahoo"], "")
        except Exception as e:
            print(f"{r['Yahoo']}: sin volumen BYMA ({e})")
    for nombre, fn in (("verificación de precios", lambda: verificar_precios(filas, {y: p for y, p in panel_px_hoy.items() if y not in sospechosos})),
                       ("condición 6 con volumen BYMA", lambda: cond6_byma(filas, {y: d for y, d in series_ohlc.items() if y not in sospechosos})),
                       ("análisis sobre la serie BYMA", lambda: analisis_byma(filas, {y: d for y, d in series_ohlc.items() if y not in sospechosos}))):
        try:
            fn()
        except Exception as e:
            print(f"{nombre}: {type(e).__name__}: {e}")
    try:
        _vol_propio_guardar(prop, filas, series, panel_hoy, nuevo, fecha_p, sospechosos, series_ohlc, panel_px_hoy)
    except Exception as e:
        print("historial propio de volumen: no se pudo guardar", e)
    ok = sum(1 for r in filas if r.get("BYMA Coincide") == "Sí")
    dif = sum(1 for r in filas if r.get("BYMA Coincide") == "No")
    pv = sum(1 for r in filas if r.get("Precio ARS verificado") == "SÍ")
    pn = sum(1 for r in filas if r.get("Precio ARS verificado") == "NO")
    print(f"Verificación cruzada: precio en pesos contra BYMA: {pv} coinciden, {pn} difieren | análisis USD vs BYMA: {ok} coinciden, {dif} difieren")

def auditoria(filas):
    """Compara tu Excel con lo calculado y guarda auditoria_excel.csv (un hallazgo por línea):
    enlaces que no coinciden, precios en pesos que difieren, Vol. Alerta que difiere mucho, y tickers sin
    datos de BYMA."""
    propios = {str(x.get("Símbolo")) for x in filas}
    lim_p, lim_v = float(P["auditoria_dif_precio_pct"]), float(P["auditoria_dif_vol_pct"])
    hall, vistos = [], set()

    def add(r, tema, detalle, excel="", calc="", sug="", prio="Crítico"):
        hall.append({"Símbolo": r.get("Símbolo"), "Tema": tema, "Detalle": detalle, "Valor Excel": excel,
                     "Valor calculado": calc, "Sugerencia": sug, "Prioridad": prio})

    def sig2(x):
        return round(x, -int(np.floor(np.log10(x))) + 1) if x > 0 else x

    for r in filas:
        sim = str(r.get("Símbolo") or "")
        if sim in vistos:
            add(r, "Excel", "Ticker repetido en la lista", sug="Deja una sola fila")
        vistos.add(sim)
        link = r.get("Link") or ""
        m = re.search(r"BCBA(?:%3A|:|-)([A-Za-z0-9.]+)", link)
        if not link:
            add(r, "Enlace", "Sin enlace al gráfico de BYMA")
        elif m and m.group(1).upper() != sim.upper():
            cod = m.group(1)
            if cod in propios:
                add(r, "Enlace", f"El enlace apunta al gráfico de otro ticker de tu lista ({cod})", sim, cod,
                    f"Cambia el enlace para que termine en BCBA%3A{sim}")
            else:
                add(r, "Enlace", f"El enlace usa otro código ({cod})", sim, cod,
                    f"Si {cod} es el código BYMA correcto no hace falta cambiar nada: el sistema lo usa para el volumen", "Aviso")
        if r.get("País") == "USA" and r.get("Tipo especie", "CEDEAR") == "CEDEAR" and not r.get("Ratio"):
            add(r, "Ratio", "No se pudo determinar el ratio del CEDEAR (falta el ratio y el precio en pesos del Excel)",
                sug="Escribe el ratio en la columna Ratio de tickers.csv o actualiza el precio en pesos del Excel")
        try:
            px_x, px_c = float(r.get("Precio Excel ARS") or 0), float(r.get("Precio ARS") or 0)
        except ValueError:
            px_x = px_c = 0.0
        if r.get("País") == "USA" and px_x > 0 and px_c > 0:
            d = (px_c / px_x - 1) * 100
            if abs(d) >= lim_p:
                tope = " (el ratio está en el tope de la tabla)" if str(r.get("Ratio")) in ("300", "300.0") else ""
                add(r, "Precio", f"El precio en pesos calculado difiere {d:+.0f}% del de tu Excel{tope}; ratio usado: {r.get('Ratio')}",
                    f"{px_x:,.2f}", f"{px_c:,.2f}",
                    "Actualiza el precio del Excel al de hoy o escribe el ratio correcto en la columna Ratio; si no puedes, pásalo a NO OPERAR!")
        dp_ = _num(r.get("Dif vs mercado %"))
        if dp_ is not None and abs(dp_) > float(P["precio_ars_tol_pct"]):
            ri = r.get("Ratio inferido")
            add(r, "Precio BYMA", f"El precio en pesos calculado difiere {dp_:+.1f}% (respecto de lo que muestra el mercado en conjunto) del precio real de BYMA ({_num(r.get('Precio BYMA ARS (panel)')):,.2f}); ratio usado {r.get('Ratio')} ({r.get('Ratio fuente')}), ratio que explicaría el precio real: {ri}",
                f"{_num(r.get('Precio ARS')) or 0:,.2f}", f"{_num(r.get('Precio BYMA ARS (panel)')):,.2f}",
                f"Si el ratio {ri} es el correcto, agrégalo en ajustes.csv (Símbolo, Ratio, {ri}); si no, revisa el dólar usado",
                "Aviso" if _brecha_menor(r) else "Crítico")
        if r.get("BYMA Coincide") == "No":
            add(r, "BYMA vs EE. UU.", f"El análisis sobre la serie BYMA difiere del de EE. UU. (Cumple {r.get('Cumple')} contra {r.get('BYMA Cumple')}; difiere en: {r.get('BYMA Difiere en') or 'señal'})",
                r.get("Cumple"), r.get("BYMA Cumple"), "Revisa el gráfico del CEDEAR en BYMA: la diferencia suele venir del dólar, de la liquidez local o del volumen", "Aviso")
        try:
            dv, ex, calc = float(r.get("Dif Vol Alerta %")), float(r.get("Vol. Alerta")), float(r.get("Vol Alerta calc"))
        except (TypeError, ValueError):
            dv = None
        if dv is not None and abs(dv) >= lim_v:
            nota_us = " · parece un volumen de EE. UU., no de BYMA" if ex >= 20 * calc else ""
            info = " (informativo: con vol_alerta_fuente=dinamico el Excel no cambia la alerta)" if P["vol_alerta_fuente"] != "excel" else ""
            add(r, "Volumen", f"Tu Vol. Alerta difiere del calculado ({dv:+.0f}%): calculado = promedio de {P['vol_base_dias']} días × {P['vol_alerta_x']}"
                f" · fuente {r.get('Fuente volumen') or '—'}{nota_us}",
                f"{ex:,.0f}", f"{calc:,.0f}", f"Sugerido: {sig2(calc):,.0f}{info}", "Ajuste")
        if r.get("En BYMA (data912)") == "NO":
            add(r, "BYMA", "No figura en el panel de especies de BYMA de data912",
                sug="Verifica su código BYMA (agrega el correcto al final del enlace) o pásalo a NO OPERAR!")
        elif str(r.get("Cobertura volumen", "")).startswith("Sospechoso"):
            add(r, "Volumen", f"El volumen BYMA tiene escala de EE. UU. y se descartó ({r.get('Motivo volumen') or ''})",
                sug="Revisa el código BYMA del ticker y la fuente: el dato parece del mercado de EE. UU.")
        elif r.get("Cobertura volumen") == "Sin datos" or r.get("Fuente volumen") in ("—", None, ""):
            add(r, "Volumen", f"Sin datos de volumen en ninguna fuente ({r.get('Motivo volumen') or 'sin motivo'})",
                sug="Revisa el código BYMA del ticker")
    cols = ["Símbolo", "Tema", "Detalle", "Valor Excel", "Valor calculado", "Sugerencia", "Prioridad"]
    orden = {"Crítico": 0, "Aviso": 1, "Ajuste": 2}
    hall.sort(key=lambda h: orden.get(h["Prioridad"], 9))                 # lo crítico primero (orden estable)
    pd.DataFrame(hall, columns=cols).to_csv("auditoria_excel.csv", index=False)
    cnt, cp = {}, {}
    for h in hall:
        cnt[h["Tema"]] = cnt.get(h["Tema"], 0) + 1
        cp[h["Prioridad"]] = cp.get(h["Prioridad"], 0) + 1
    print("Auditoría del Excel:", cnt or "sin hallazgos", "| por prioridad:", cp)

def _brecha_menor(r):
    """Ratio confirmado (manual, verificado con BYMA o local) y diferencia de precio menor a 6%: no es un error de ratio, es la brecha
    entre el último precio operado del CEDEAR (poco líquido) y su valor teórico (EE. UU. x dólar / ratio)."""
    fuente = str(r.get("Ratio fuente", ""))
    d = _num(r.get("Dif vs mercado %"))
    return d is not None and abs(d) < 6 and (fuente.startswith("manual") or fuente.startswith("verificado") or fuente.startswith("Local"))

def informe_calidad(filas):
    """Resumen automático de la calidad de los datos del día y de qué conviene ajustar. Escribe informe_calidad.json y
    ajustes_sugeridos.csv (ajustes que se pueden aplicar copiándolos a ajustes.csv)."""
    ids = lambda cond: [r["Símbolo"] for r in filas if cond(r)]
    cedears = lambda r: r.get("País") == "USA"
    ch = []
    def add(nombre, sev, lista, reco):
        ch.append({"chequeo": nombre, "severidad": sev, "cantidad": len(lista), "especies": lista[:15], "recomendacion": reco})
    add("Volumen BYMA con escala de EE. UU. (descartado)", "Crítico", ids(lambda r: str(r.get("Cobertura volumen", "")).startswith("Sospechoso")),
        "Revisar el código BYMA y la fuente de esas especies: el dato parecía del mercado de EE. UU. y no se usó ni se guardó.")
    add("Sin volumen BYMA en ninguna fuente", "Crítico", ids(lambda r: r.get("Cobertura volumen") == "Sin datos"),
        "No tienen alerta de volumen BYMA. El historial propio se arma solo con el panel y servirá a partir de 20 días de datos.")
    add("Precio en pesos que no coincide con el de BYMA", "Crítico", ids(lambda r: r.get("Precio ARS verificado") == "NO" and not _brecha_menor(r)),
        "Revisar el ratio y el dólar. Si el ratio inferido es correcto, copiarlo de ajustes_sugeridos.csv a ajustes.csv.")
    add("Precio del CEDEAR apartado del valor teórico (ratio confirmado, diferencia menor a 6%)", "Aviso", ids(lambda r: r.get("Precio ARS verificado") == "NO" and _brecha_menor(r)),
        "El ratio es correcto: la diferencia viene de que el último precio operado en BYMA (poco líquido) se aparta del teórico. No hace falta corregir nada.")
    add("CEDEARs cuya condición 6 (volumen de compra) usó el respaldo de EE. UU. por no tener serie BYMA", "Aviso",
        ids(lambda r: cedears(r) and str(r.get("Vol rel máx fuente", "")).startswith("EE. UU.")),
        "Sin serie BYMA con precios y volumen no se puede evaluar el volumen del CEDEAR; se usa el de EE. UU. hasta juntar historial.")
    add("Picos de compra de EE. UU. (≥3x) en las últimas 10 ruedas", "Info", ids(lambda r: cedears(r) and r.get("Alerta volumen EE. UU.")),
        "Alerta independiente: mirar si BYMA lo reflejó en las ruedas siguientes (columna «EE. UU. → BYMA»). No es una señal de compra.")
    add("Ratios corregidos automáticamente con el precio de BYMA", "Aviso", ids(lambda r: str(r.get("Ratio fuente", "")).startswith("inferido")),
        "El ratio estimado con el precio del Excel no coincidía con el precio real de BYMA; quedó guardado en ratios_verificados.csv.")
    add("Ratios aún estimados con el precio del Excel (sin verificar con BYMA)", "Aviso", ids(lambda r: str(r.get("Ratio fuente", "")).startswith("estimado")),
        "Pueden saltar de un día a otro si el precio del Excel está viejo. Cargar el ratio en ajustes.csv (Símbolo, Ratio, valor) lo fija.")
    add("Análisis de EE. UU. y de BYMA que no coinciden", "Aviso", ids(lambda r: r.get("BYMA Coincide") == "No"),
        "Comparar con el gráfico del CEDEAR en BYMA: la diferencia suele venir del dólar, de la liquidez local o del volumen.")
    add("CEDEARs sin precio de BYMA para verificar", "Aviso", ids(lambda r: cedears(r) and r.get("Precio BYMA ARS (panel)") in ("", None)),
        "No se pudo contrastar el precio en pesos con el panel de BYMA.")
    add("Sin serie BYMA con precios para el análisis nativo", "Aviso", ids(lambda r: str(r.get("BYMA Serie", "")).startswith(("Sin serie", "Serie BYMA corta", "Error", "Sin resultado"))),
        "Se analizan solo con el activo de EE. UU. El historial propio de precios se completa con cada corrida.")
    add("Volumen BYMA desactualizado (más de 4 días)", "Aviso", ids(lambda r: "desactualizado" in str(r.get("Fuente volumen", ""))),
        "Especies sin operaciones recientes en BYMA o fuente atrasada.")
    add("Cubiertos solo con historial propio (menos de 12 meses)", "Aviso", ids(lambda r: r.get("Cobertura volumen") == "Historial propio"),
        "El promedio mejora con los días: es menos confiable que uno de 252 ruedas.")
    add("Vol. Alerta del Excel con escala de EE. UU.", "Aviso", ids(lambda r: (_num(r.get("Vol. Alerta")) or 0) >= 1e6),
        "El sistema usa su cálculo propio; conviene corregir o vaciar esa columna del Excel (ver vol_alerta_sugerido.csv).")
    add("Alertas de volumen BYMA hoy", "Info", ids(lambda r: r.get("Alerta volumen") == "SÍ"), "Radar de atención; no es una señal de compra.")
    add("Alertas de volumen BYMA en las últimas 60 ruedas que hoy ya no figuran", "Info",
        ids(lambda r: (_num(r.get("Alertas BYMA 60r (n)")) or 0) > 0 and r.get("Alerta volumen") != "SÍ"),
        "Mirar las fechas en la columna «Alertas BYMA 60r (fechas)» y compararlas con el gráfico.")
    cob = {}
    for r in filas:
        cob[r.get("Cobertura volumen", "—")] = cob.get(r.get("Cobertura volumen", "—"), 0) + 1
    rep_ = {"fecha": str(_hoy().date()), "especies": len(filas), "cobertura_volumen": cob,
            "criticos": sum(c["cantidad"] for c in ch if c["severidad"] == "Crítico"), "chequeos": ch}
    with open("informe_calidad.json", "w", encoding="utf-8") as f:
        json.dump(rep_, f, ensure_ascii=False, indent=1)
    sug = []
    for r in filas:
        ri, usado = _num(r.get("Ratio inferido")), _num(r.get("Ratio"))
        if r.get("Precio ARS verificado") == "NO" and ri not in (None, "") and float(ri) == int(float(ri)) and ri != usado:
            sug.append({"Símbolo": r["Símbolo"], "Campo": "Ratio", "Valor": int(ri), "Valor actual": r.get("Ratio"),
                        "Motivo": f"Con ratio {int(ri)} el precio en pesos coincide con el de BYMA ({_num(r.get('Precio BYMA ARS (panel)')):,.2f}); diferencia actual {_num(r.get('Dif precio ARS %')):+.1f}%"})
    pd.DataFrame(sug, columns=["Símbolo", "Campo", "Valor", "Valor actual", "Motivo"]).to_csv("ajustes_sugeridos.csv", index=False)
    print("Calidad de datos:", {c["chequeo"][:38]: c["cantidad"] for c in ch if c["cantidad"]}, "| ajustes sugeridos:", len(sug))

if __name__ == "__main__":
    lista, filas, usd = cargar(), [], dolar()
    fuente = P["dolar"]
    if not usd:
        usd, fuente = dolar_implicito(), "implícito (ADR)"
    print(f"Dólar {fuente}: {usd}")
    DOLAR_USADO = usd
    bench = {"USA": referencia("SPY"), "ARG": referencia("^MERV")}
    for i in range(0, len(lista), 25):
        lote = lista[i:i + 25]
        datos = bajar([m["Yahoo"] for m in lote])
        for m in lote:
            try:
                nota_px = ""
                if m["País"] == "ARG" and m["Yahoo"].endswith(".BA"):
                    try:
                        sim = m["Yahoo"][:-3]
                        volumen_data912([sim])
                        datos[m["Yahoo"]], nota_px = parchar_ultimas_ruedas(datos[m["Yahoo"]], sim)
                        if nota_px and nota_px != "Yahoo al día":
                            print(f"{m['Yahoo']}: {nota_px}")
                    except Exception as e:
                        nota_px = f"parche no aplicado ({type(e).__name__})"
                res = analizar(datos[m["Yahoo"]], m, bench.get(m["País"]), usd)
                if res and m["País"] == "ARG":
                    res["Serie de precio"] = nota_px or "Yahoo"
                filas.append(res) if res else print(f"{m['Yahoo']}: pocos datos")
            except Exception as e:
                print(f"{m['Yahoo']}: {e}")
        print(f"{min(i + 25, len(lista))}/{len(lista)}")
    agregar_largo(filas)
    minervini_rs(filas)
    vol_byma(filas)
    for r in filas:
        if int(r["Cumple"][0]) >= P["enriquecer_desde_cumple"]:
            enriquecer(r)
        cerrar(r)
    amplitud(filas)
    auditoria(filas)
    informe_calidad(filas)
    pd.DataFrame(filas).to_csv("resultado_screener.csv", index=False)
    print(f"Listo: {len(filas)} especies en resultado_screener.csv")
