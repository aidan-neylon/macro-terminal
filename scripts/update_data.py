#!/usr/bin/env python3
"""Fetch market and macro data, compute statistics, write docs/data.json."""
import argparse, io, json, os, pathlib, sys, datetime as dt
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "data.json"
FRED = ["DGS1","DGS2","DGS5","DGS10","DGS20","DGS30","DFII10","T10YIE","BAMLH0A0HYM2","BAMLC0A0CM",
        "NFCI","M2SL","UNRATE","PCEPILFE","CPIAUCSL","PPIACO","GDPC1","GNP","GDP","SOFR","IORB","EFFR"]
YF = {"gold":"GC=F","silver":"SI=F","copper":"HG=F","oil":"CL=F","brent":"BZ=F","natgas":"NG=F",
      "btc":"BTC-USD","eth":"ETH-USD","spx":"^GSPC","nasdaq":"^IXIC","ndx":"^NDX","dow":"^DJI","russell":"^RUT",
      "rsp":"RSP","vix":"^VIX","move":"^MOVE","dxy":"DX-Y.NYB","eurusd":"EURUSD=X","usdjpy":"JPY=X",
      "gbpusd":"GBPUSD=X","usdchf":"CHF=X","eurostoxx":"^STOXX50E","dax":"^GDAXI","ftse":"^FTSE",
      "nikkei":"^N225","hangseng":"^HSI","shanghai":"000001.SS"}
CORR = ["gold","silver","copper","oil","btc"]
COT_MARKETS = {"Euro FX":"EURO FX -","British pound":"BRITISH POUND","Japanese yen":"JAPANESE YEN","Swiss franc":"SWISS FRANC",
               "Canadian dollar":"CANADIAN DOLLAR","Australian dollar":"AUSTRALIAN DOLLAR","NZ dollar":"NZ DOLLAR",
               "Bitcoin (CME)":"BITCOIN -","E-mini S&P 500":"E-MINI S&P 500 -"}

def log(*a): print(*a, file=sys.stderr, flush=True)

# ---------- loaders ----------
def fred_live(sid):
    import requests
    key = os.environ.get("FRED_API_KEY", "").strip()
    if key:
        r = requests.get("https://api.stlouisfed.org/fred/series/observations",
                         params={"series_id": sid, "api_key": key, "file_type": "json", "observation_start": "2015-01-01"},
                         timeout=(5, 15))
        r.raise_for_status()
        obs = r.json().get("observations", [])
        d = pd.DataFrame(obs)[["date", "value"]]
        d["date"] = pd.to_datetime(d["date"])
        d["value"] = pd.to_numeric(d["value"], errors="coerce")
        return d.dropna().set_index("date")["value"]
    r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": sid}, timeout=(5, 15),
                     headers={"User-Agent": "Mozilla/5.0 macro-terminal"})
    r.raise_for_status()
    return parse_fred(io.StringIO(r.text))

def parse_fred(buf):
    d = pd.read_csv(buf); d.columns = ["date", "v"]
    d["date"] = pd.to_datetime(d["date"]); d["v"] = pd.to_numeric(d["v"], errors="coerce")
    return d.dropna().set_index("date")["v"]

def yf_live(tickers):
    import yfinance as yf
    out = {}
    log(f"Fetching {len(tickers)} Yahoo Finance tickers...")
    for k, t in tickers.items():
        try:
            h = yf.Ticker(t).history(start="2019-12-01", auto_adjust=False, timeout=15)
            if len(h):
                h.index = pd.to_datetime(h.index).tz_localize(None).normalize()
                out[k] = h[["Open","High","Low","Close"]].dropna()
        except Exception as e:
            log("yfinance failed", k, t, e)
    log(f"Yahoo Finance done: {len(out)}/{len(tickers)} ok")
    return out

def offline_loaders(folder):
    f = pathlib.Path(folder)
    def fred(sid):
        if sid in ("SOFR", "EFFR"):
            d = pd.read_csv(f / "daily.csv"); d.columns = [c.strip() for c in d.columns]
            d["observation_date"] = pd.to_datetime(d["observation_date"]); return pd.to_numeric(d.set_index("observation_date")[sid], errors="coerce").dropna()
        if sid == "IORB":
            d = pd.read_csv(f / "daily,_7-day.csv"); d["observation_date"] = pd.to_datetime(d["observation_date"])
            return pd.to_numeric(d.set_index("observation_date")["IORB"], errors="coerce").dropna()
        p = f / f"{sid}.csv"
        if not p.exists(): raise FileNotFoundError(p)
        return parse_fred(p)
    names = {"gold":"gold_1.csv","silver":"silver.csv","copper":"copper.csv","oil":"oil.csv"}
    def prices(_):
        out = {}
        for k, n in names.items():
            d = pd.read_csv(f / n, thousands=","); d["Date"] = pd.to_datetime(d["Date"], format="%m/%d/%Y")
            out[k] = d.sort_values("Date").set_index("Date")[["Open","High","Low","Close"]].dropna()
        try:
            t = (f / "btc.csv").read_text(encoding="utf-8", errors="ignore").splitlines()
            i = [k for k, l in enumerate(t) if l.startswith('"Date"')][0]
            rows = [l for l in t[i:] if l.startswith('"') and "Upgrade" not in l]
            d = pd.read_csv(io.StringIO("\n".join(rows)), thousands=","); d["Date"] = pd.to_datetime(d["Date"], format="%b %d, %Y")
            out["btc"] = d.sort_values("Date").set_index("Date")[["Open","High","Low","Close"]]
        except Exception as e: log("btc offline", e)
        m = pd.read_csv(f / "move-index.csv", parse_dates=["date"]).set_index("date")
        out["move"] = pd.DataFrame({"Close": m["move_value"], "Open": m["move_value"], "High": m["move_value"], "Low": m["move_value"]})
        return out
    return fred, prices

# ---------- statistics ----------
def r2(x, n=2): return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), n)

def ago(s, days):
    x = s[: s.index[-1] - pd.Timedelta(days=days)]
    return None if x.empty else float(x.iloc[-1])

def chg(s):
    last = float(s.iloc[-1])
    return {"last": r2(last, 4), "date": s.index[-1].strftime("%Y-%m-%d"), "w1": r2(ago(s, 7), 4), "m1": r2(ago(s, 30), 4), "y1": r2(ago(s, 365), 4)}

def asset_stats(df, crypto=False):
    c = df["Close"].dropna(); last = float(c.iloc[-1]); d = c.index[-1]
    def pct(a): return None if not a else r2((last / a - 1) * 100, 2)
    yb = c[: f"{d.year-1}-12-31"]; ybase = float(yb.iloc[-1]) if len(yb) else None
    y1 = c[d - pd.Timedelta(days=365):]
    r = np.log(c).diff().dropna()
    return {"last": r2(last, 3), "date": d.strftime("%Y-%m-%d"),
            "d1": pct(float(c.iloc[-2])) if len(c) >= 2 else None, "w1": pct(ago(c, 7)), "m1": pct(ago(c, 30)), "m3": pct(ago(c, 91)),
            "ytd": pct(ybase), "y1": pct(ago(c, 365)), "since2020": pct(float(c.iloc[0])) if c.index[0] <= pd.Timestamp("2020-01-31") else None,
            "hi52": r2(y1.max(), 3), "hi52_date": y1.idxmax().strftime("%Y-%m-%d"), "lo52": r2(y1.min(), 3),
            "from_hi": r2((last / float(y1.max()) - 1) * 100, 1),
            "vol30": r2(r.tail(30).std() * np.sqrt(365 if crypto else 252) * 100, 1) if len(r) >= 2 else None,
            "ma50": r2(c.tail(50).mean(), 3) if len(c) >= 50 else None, "ma200": r2(c.tail(200).mean(), 3) if len(c) >= 200 else None}

def thin(frame, step=5):
    return frame.iloc[::-1].iloc[::step].iloc[::-1]

def fail_status(old_status, key, err):
    prev = old_status.get(key) if isinstance(old_status.get(key), dict) else {}
    st = {"ok": False, "stale": True, "error": str(err)[:80]}
    if prev.get("obs"): st["obs"] = prev["obs"]
    return st

def build(fred_fn, price_fn, old):
    out = {"generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "status": {}}
    old = old or {}
    old_status = old.get("status", {})
    old_fred = old.get("fred", {})
    old_assets = old.get("assets", {})

    # FRED
    log(f"Fetching {len(FRED)} FRED series...")
    F = {}
    out["fred"] = {}
    for sid in FRED:
        try:
            F[sid] = fred_fn(sid)
            out["fred"][sid] = chg(F[sid])
            out["status"][sid] = {"ok": True, "obs": F[sid].index[-1].strftime("%Y-%m-%d")}
        except Exception as e:
            log("FRED failed", sid, e)
            out["status"][sid] = fail_status(old_status, sid, e)
            if sid in old_fred:
                out["fred"][sid] = old_fred[sid]
    log(f"FRED done: {len(F)}/{len(FRED)} ok")

    def yoy(s, n=12): return r2((s.iloc[-1] / s.iloc[-1 - n] - 1) * 100, 2) if s is not None and len(s) > n else None
    def mom(s): return r2((s.iloc[-1] / s.iloc[-2] - 1) * 100, 2) if len(s) > 1 else None
    def saar(s): return r2(((s.iloc[-1] / s.iloc[-2]) ** 4 - 1) * 100, 2) if len(s) > 1 else None

    m = dict(old.get("macro", {}))
    if "GDPC1" in F and len(F["GDPC1"]) >= 3:
        m.update(gdp_qoq_saar=saar(F["GDPC1"]), gdp_prev_saar=r2(((F["GDPC1"].iloc[-2] / F["GDPC1"].iloc[-3]) ** 4 - 1) * 100, 2), gdp_yoy=yoy(F["GDPC1"], 4), gdp_date=F["GDPC1"].index[-1].strftime("%Y-%m-%d"))
    if "GNP" in F: m.update(gnp_yoy=yoy(F["GNP"], 4), gnp_qoq=mom(F["GNP"]))
    if "CPIAUCSL" in F and len(F["CPIAUCSL"]) >= 14:
        m.update(cpi_yoy=yoy(F["CPIAUCSL"]), cpi_mom=mom(F["CPIAUCSL"]), cpi_yoy_prev=r2((F["CPIAUCSL"].iloc[-2] / F["CPIAUCSL"].iloc[-14] - 1) * 100, 2), cpi_date=F["CPIAUCSL"].index[-1].strftime("%Y-%m-%d"))
    if "PCEPILFE" in F and len(F["PCEPILFE"]) >= 14:
        m.update(core_pce_yoy=yoy(F["PCEPILFE"]), core_pce_mom=mom(F["PCEPILFE"]), core_pce_yoy_prev=r2((F["PCEPILFE"].iloc[-2] / F["PCEPILFE"].iloc[-14] - 1) * 100, 2))
    if "PPIACO" in F: m.update(ppi_yoy=yoy(F["PPIACO"]), ppi_mom=mom(F["PPIACO"]))
    if "UNRATE" in F and len(F["UNRATE"]) >= 13:
        m.update(unrate=r2(F["UNRATE"].iloc[-1], 1), unrate_prev=r2(F["UNRATE"].iloc[-2], 1), unrate_1y=r2(F["UNRATE"].iloc[-13], 1))
    if "M2SL" in F: m.update(m2_yoy=yoy(F["M2SL"]), m2_mom=mom(F["M2SL"]))
    out["macro"] = m

    ten = {"1Y":"DGS1","2Y":"DGS2","5Y":"DGS5","10Y":"DGS10","20Y":"DGS20","30Y":"DGS30"}
    old_curve = {row["t"]: row for row in old.get("curve", [])}
    curve = []
    for t, s in ten.items():
        if s in F:
            curve.append({"t": t, "now": r2(F[s].iloc[-1], 2), "w1": r2(ago(F[s], 7), 2), "m1": r2(ago(F[s], 30), 2), "y1": r2(ago(F[s], 365), 2)})
        elif t in old_curve:
            curve.append(old_curve[t])
    out["curve"] = curve

    if "DGS2" in F and "DGS10" in F:
        out["spreads"] = {"s2s10": r2((F["DGS10"].iloc[-1] - F["DGS2"].iloc[-1]) * 100, 0), "s10s30": r2((F["DGS30"].iloc[-1] - F["DGS10"].iloc[-1]) * 100, 0) if "DGS30" in F else old.get("spreads", {}).get("s10s30")}

    if "SOFR" in F and "IORB" in F:
        j = pd.concat([F["SOFR"], F["IORB"]], axis=1, keys=["s", "i"], sort=True).dropna().tail(60)
        if len(j):
            out["funding"] = {"series": [{"d": i.strftime("%m-%d"), "v": int(round((r.s - r.i) * 100))} for i, r in j.iterrows()], "last_bp": int(round((j.s.iloc[-1] - j.i.iloc[-1]) * 100)), "date": j.index[-1].strftime("%Y-%m-%d")}

    P = price_fn(YF)
    out["assets"] = {}
    for k in YF:
        if k in P:
            try:
                out["assets"][k] = dict(asset_stats(P[k], k in ("btc", "eth")), ticker=YF.get(k, k))
                out["status"][k] = {"ok": True, "obs": P[k].index[-1].strftime("%Y-%m-%d")}
            except Exception as e:
                log("stats failed", k, e)
                out["status"][k] = fail_status(old_status, k, e)
                if k in old_assets: out["assets"][k] = old_assets[k]
        else:
            out["status"][k] = fail_status(old_status, k, "no data")
            if k in old_assets: out["assets"][k] = old_assets[k]

    ks = [k for k in ["gold", "silver", "copper", "oil"] if k in P]
    if len(ks) >= 2:
        C = pd.concat({k: P[k]["Close"] for k in ks}, axis=1, sort=True).dropna()
        if len(C):
            yr = C.index[-1].year
            pre = C[: f"{yr-1}-12-31"]
            if len(pre):
                base = pre.iloc[-1]
                I = (C[f"{yr}-01-01":] / base * 100).round(1); T = thin(I)
                out["indexed"] = [{"d": i.strftime("%b %d"), **{k: float(r[k]) for k in ks}} for i, r in T.iterrows()]
                if "copper" in C and "gold" in C and "silver" in C:
                    cg = (C.copper / C.gold * 1000)[f"{yr}-01-01":]; gs = (C.gold / C.silver)[f"{yr}-01-01":]
                    if len(cg) and len(gs):
                        out["ratios"] = {"series": [{"d": i.strftime("%b %d"), "cg": r2(cg[i], 3), "gs": r2(gs[i], 1)} for i in T.index], "cg_now": r2(cg.iloc[-1], 3), "cg_start": r2(cg.iloc[0], 3), "cg_peak": r2(cg.max(), 3), "cg_peak_date": cg.idxmax().strftime("%Y-%m-%d"), "gs_now": r2(gs.iloc[-1], 1), "gs_start": r2(gs.iloc[0], 1)}

    cs = [k for k in CORR if k in P]
    if len(cs) >= 2:
        R = pd.concat({k: np.log(P[k]["Close"]).diff() for k in cs}, axis=1, sort=True).dropna()
        if len(R) >= 2:
            out["corr"] = {"names": cs, "y1": R.tail(252).corr().round(2).values.tolist(), "d60": R.tail(60).corr().round(2).values.tolist(), "n": int(len(R))}

    if "move" in P:
        s = P["move"]["Close"].dropna()
        if len(s):
            last = float(s.iloc[-1]); ma = s.rolling(200).mean()
            since = s["2010":] if len(s["2010":]) > 250 else s
            out["move"] = {"last": r2(last, 1), "ma200": r2(ma.iloc[-1], 1), "m1": r2(ago(s, 30), 1), "peak_2026": r2(s[f"{s.index[-1].year}":].max(), 1), "pct_rank": r2((since < last).mean() * 100, 0),
                           "series": [{"d": i.strftime("%m-%d"), "v": r2(v, 1), "m": r2(ma[i], 1)} for i, v in s.tail(75).items()]}

    log("Fetching CFTC COT...")
    try:
        out["cot"] = cot_live() if not ARGS.offline else old.get("cot")
        if out["cot"]: out["status"]["cot"] = {"ok": True, "obs": out["cot"]["date"]}
    except Exception as e:
        log("COT failed", e); out["cot"] = old.get("cot"); out["status"]["cot"] = fail_status(old_status, "cot", e)

    for key in ("curve", "spreads", "funding", "assets", "indexed", "ratios", "corr", "move", "cot"):
        if not out.get(key) and old.get(key):
            out[key] = old[key]

    return out

def cot_live():
    import requests
    base = "https://publicreporting.cftc.gov/resource/6dca-aqww.json"
    d = requests.get(base, params={"$select": "max(report_date_as_yyyy_mm_dd) as d"}, timeout=(5, 15)).json()[0]["d"]
    rows = requests.get(base, params={"$where": f"report_date_as_yyyy_mm_dd='{d}'", "$limit": 5000}, timeout=(5, 15)).json()
    res = []
    for label, key in COT_MARKETS.items():
        for r in rows:
            n = r.get("market_and_exchange_names", "")
            if key in n and ("CHICAGO MERCANTILE" in n or "CME" in n):
                res.append({"name": label, "oi": int(float(r["open_interest_all"])), "long": int(float(r["noncomm_positions_long_all"])), "short": int(float(r["noncomm_positions_short_all"])),
                            "d_long": int(float(r.get("change_in_noncomm_long_all", 0))), "d_short": int(float(r.get("change_in_noncomm_short_all", 0)))}); break
    return {"date": d[:10], "rows": res}

ap = argparse.ArgumentParser(); ap.add_argument("--offline"); ARGS = ap.parse_args()
if __name__ == "__main__":
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    if ARGS.offline: fred_fn, price_fn = offline_loaders(ARGS.offline)
    else: fred_fn, price_fn = fred_live, yf_live
    data = build(fred_fn, price_fn, old)
    OUT.parent.mkdir(exist_ok=True); tmp = OUT.with_suffix(".tmp"); tmp.write_text(json.dumps(data, separators=(",", ":"))); tmp.replace(OUT)
    ok = sum(1 for v in data["status"].values() if isinstance(v, dict) and v.get("ok"))
    log(f"wrote {OUT} ({ok}/{len(data['status'])} sources ok)")
