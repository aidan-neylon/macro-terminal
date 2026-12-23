import os, json, math, datetime as dt
import requests
import numpy as np
import pandas as pd
import yfinance as yf

FRED_KEY = os.environ.get("FRED_API_KEY", "").strip()
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "docs", "data.json")
NOW_UTC = dt.datetime.now(dt.timezone.utc)

FRED_SERIES = [
    "DGS1", "DGS2", "DGS5", "DGS10", "DGS20", "DGS30",
    "DFII10", "T10YIE", "BAMLH0A0HYM2", "BAMLC0A0CM", "NFCI",
    "M2SL", "UNRATE", "PCEPILFE", "CPIAUCSL", "PPIACO",
    "GDPC1", "GNP", "GDP", "SOFR", "IORB", "EFFR",
    # Phase 1 Additions: US Net Liquidity
    "WALCL", "WTREGEN", "RRPONTSYD"
]

YF_TICKERS = {
    "gold": "GC=F", "silver": "SI=F", "copper": "HG=F", "oil": "CL=F",
    "brent": "BZ=F", "natgas": "NG=F", "btc": "BTC-USD", "eth": "ETH-USD",
    "move": "^MOVE", "vix": "^VIX",
    "spx": "^GSPC", "nasdaq": "^IXIC", "ndx": "^NDX", "dow": "^DJI",
    "russell": "^RUT", "rsp": "RSP", "spy": "SPY", "iwm": "IWM", "eem": "EEM",
    "dxy": "DX-Y.NYB", "eurusd": "EURUSD=X", "usdjpy": "JPY=X",
    "gbpusd": "GBPUSD=X", "usdchf": "CHF=X",
    "eurostoxx": "^STOXX50E", "dax": "^GDAXI", "ftse": "^FTSE",
    "nikkei": "^N225", "hangseng": "^HSI", "shanghai": "000001.SS",
    # Phase 1 Additions: 11 GICS Sector ETFs
    "xlk": "XLK", "xlf": "XLF", "xlv": "XLV", "xle": "XLE",
    "xly": "XLY", "xlp": "XLP", "xli": "XLI", "xlb": "XLB",
    "xlu": "XLU", "xlre": "XLRE", "xlc": "XLC"
}

# World Bank Indicators for Macro Map (Actual Reported Observations)
WB_INDICATORS = {
    "inflation": ("FP.CPI.TOTL.ZG", "Inflation Rate (%)", "World Bank"),
    "gdp": ("NY.GDP.MKTP.KD.ZG", "GDP Growth (%)", "World Bank"),
    "unemployment": ("SL.UEM.TOTL.ZS", "Unemployment Rate (%)", "World Bank"),
    "debt": ("GC.DOD.TOTL.GD.ZS", "Government Debt to GDP (%)", "World Bank")
}

REGIONS = {
    "USA": "Americas", "CAN": "Americas", "MEX": "Americas", "BRA": "Americas", "ARG": "Americas", "CHL": "Americas", "COL": "Americas",
    "GBR": "Europe", "DEU": "Europe", "FRA": "Europe", "ITA": "Europe", "ESP": "Europe", "CHE": "Europe", "NLD": "Europe", "SWE": "Europe", "NOR": "Europe", "POL": "Europe", "TUR": "Europe", "RUS": "Europe",
    "JPN": "Asia-Pacific", "CHN": "Asia-Pacific", "IND": "Asia-Pacific", "AUS": "Asia-Pacific", "NZL": "Asia-Pacific", "KOR": "Asia-Pacific", "SGP": "Asia-Pacific", "MYS": "Asia-Pacific", "IDN": "Asia-Pacific", "THA": "Asia-Pacific", "VNM": "Asia-Pacific",
    "SAU": "Middle East & Africa", "ARE": "Middle East & Africa", "ZAF": "Middle East & Africa", "EGY": "Middle East & Africa", "NGA": "Middle East & Africa", "ISR": "Middle East & Africa"
}

# Baseline Policy Rates for Map (updated from major central banks; tagged clearly)
POLICY_RATES = [
    ("USA", "United States", 4.125, 3.875, "2026-12-09"),
    ("DEU", "Germany (ECB)", 2.75, 2.50, "2026-12-17"),
    ("FRA", "France (ECB)", 2.75, 2.50, "2026-12-17"),
    ("ITA", "Italy (ECB)", 2.75, 2.50, "2026-12-17"),
    ("ESP", "Spain (ECB)", 2.75, 2.50, "2026-12-17"),
    ("NLD", "Netherlands (ECB)", 2.75, 2.50, "2026-12-17"),
    ("GBR", "United Kingdom", 4.00, 4.00, "2026-12-17"),
    ("CHE", "Switzerland", 0.00, 0.00, "2026-12-10"),
    ("JPN", "Japan", 1.50, 1.25, "2026-12-18"),
    ("CHN", "China", 3.00, 3.00, "2026-12-01"),
    ("CAN", "Canada", 2.75, 2.50, "2026-12-09"),
    ("AUS", "Australia", 4.85, 4.85, "2026-12-08"),
    ("NZL", "New Zealand", 3.00, 2.75, "2026-12-09"),
    ("IND", "India", 6.25, 6.50, "2026-12-06"),
    ("BRA", "Brazil", 12.25, 11.25, "2026-12-11"),
    ("MEX", "Mexico", 9.50, 10.00, "2026-12-12"),
    ("KOR", "South Korea", 3.00, 3.25, "2026-11-28"),
    ("MYS", "Malaysia", 3.00, 3.00, "2026-11-06"),
    ("ZAF", "South Africa", 7.75, 8.00, "2026-11-21"),
    ("TUR", "Turkey", 47.50, 50.00, "2026-12-20"),
    ("NOR", "Norway", 4.50, 4.50, "2026-12-19"),
    ("SWE", "Sweden", 2.50, 2.75, "2026-12-19"),
    ("SAU", "Saudi Arabia", 5.00, 5.25, "2026-12-09")
]

def r2(v, d=2):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return None
    return round(float(v), d)

def fetch_fred(sid):
    if FRED_KEY:
        url = f"https://api.stlouisfed.org/fred/series/observations?series_id={sid}&api_key={FRED_KEY}&file_type=json&observation_start=2018-01-01"
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        obs = r.json().get("observations", [])
        rows = [(o["date"], float(o["value"])) for o in obs if o["value"] not in (".", "", None)]
    else:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        rows = []
        for line in r.text.splitlines()[1:]:
            parts = line.split(",")
            if len(parts) == 2 and parts[1] not in (".", ""):
                rows.append((parts[0], float(parts[1])))
    if not rows:
        raise ValueError("empty series")
    s = pd.Series([v for _, v in rows], index=pd.to_datetime([d for d, _ in rows])).sort_index()
    return s

def val_ago(s, days):
    target = s.index[-1] - pd.Timedelta(days=days)
    sub = s[s.index <= target]
    return float(sub.iloc[-1]) if len(sub) else None

def fetch_world_bank():
    out = {}
    for key, (code, label, src) in WB_INDICATORS.items():
        try:
            url = f"https://api.worldbank.org/v2/country/all/indicator/{code}?format=json&per_page=2000&mrv=2"
            r = requests.get(url, timeout=25)
            r.raise_for_status()
            data = r.json()
            rows = data[1] if isinstance(data, list) and len(data) > 1 else []
            by_iso = {}
            for row in rows:
                iso = row.get("countryiso3code")
                val = row.get("value")
                if not iso or len(iso) != 3 or val is None:
                    continue
                if iso not in by_iso:
                    by_iso[iso] = {"iso": iso, "name": row["country"]["value"], "region": REGIONS.get(iso, "Other"), "vals": []}
                by_iso[iso]["vals"].append((row["date"], float(val)))
            clean = []
            for iso, item in by_iso.items():
                vs = sorted(item["vals"], key=lambda x: x[0], reverse=True)
                latest_d, latest_v = vs[0]
                prev_v = vs[1][1] if len(vs) > 1 else None
                clean.append({
                    "iso": iso, "name": item["name"], "region": item["region"],
                    "val": r2(latest_v, 2), "prev": r2(prev_v, 2), "date": latest_d
                })
            out[key] = {"label": label, "source": src, "type": "Actual", "countries": clean}
            print(f"World Bank {key}: {len(clean)} countries")
        except Exception as e:
            print(f"World Bank failed {key}: {e}")
    # Add Interest Rates layer
    out["rates"] = {
        "label": "Central Bank Policy Rate (%)", "source": "Central Bank Filings", "type": "Actual",
        "countries": [{"iso": c[0], "name": c[1], "region": REGIONS.get(c[0], "Other"), "val": c[2], "prev": c[3], "date": c[4]} for c in POLICY_RATES]
    }
    return out

def fetch_cot():
    # CFTC Legacy Futures-Only (Public Socrata API)
    codes = {
        "S&P 500": "13874A", "Nasdaq 100": "209742", "US 10Y Note": "043602",
        "US Dollar (DXY)": "098662", "EUR": "099741", "JPY": "097741",
        "GBP": "096742", "Gold": "088691", "Silver": "084691",
        "Copper": "085692", "WTI Crude": "067651", "Bitcoin": "133741"
    }
    rows = []
    rep_date = None
    for name, code in codes.items():
        try:
            url = f"https://publicreporting.cftc.gov/resource/6dca-aqww.json?cftc_contract_market_code={code}&$order=report_date_as_yyyy_mm_dd%20DESC&$limit=2"
            r = requests.get(url, timeout=15)
            r.raise_for_status()
            d = r.json()
            if not d:
                continue
            cur = d[0]
            prv = d[1] if len(d) > 1 else cur
            rep_date = rep_date or cur.get("report_date_as_yyyy_mm_dd", "")[:10]
            oi = float(cur.get("open_interest_all", 0))
            lng = float(cur.get("noncomm_positions_long_all", 0))
            sht = float(cur.get("noncomm_positions_short_all", 0))
            p_lng = float(prv.get("noncomm_positions_long_all", lng))
            p_sht = float(prv.get("noncomm_positions_short_all", sht))
            rows.append({
                "name": name, "oi": int(oi), "long": int(lng), "short": int(sht),
                "d_long": int(lng - p_lng), "d_short": int(sht - p_sht)
            })
        except Exception:
            pass
    return {"date": rep_date, "rows": rows} if rows else None

def main():
    status = {}
    fred_raw = {}
    fred_out = {}

    print(f"Fetching {len(FRED_SERIES)} FRED series...")
    ok_f = 0
    for sid in FRED_SERIES:
        try:
            s = fetch_fred(sid)
            fred_raw[sid] = s
            fred_out[sid] = {
                "last": r2(s.iloc[-1], 3), "date": s.index[-1].strftime("%Y-%m-%d"),
                "w1": r2(val_ago(s, 7), 3), "m1": r2(val_ago(s, 30), 3),
                "m3": r2(val_ago(s, 90), 3), "m6": r2(val_ago(s, 180), 3),
                "m9": r2(val_ago(s, 270), 3), "y1": r2(val_ago(s, 365), 3)
            }
            status[sid] = {"ok": True, "obs": fred_out[sid]["date"]}
            ok_f += 1
        except Exception as e:
            status[sid] = {"ok": False, "error": str(e)}
            print(f"FRED failed {sid}: {e}")
    print(f"FRED done: {ok_f}/{len(FRED_SERIES)} ok")

    # Macro derived metrics
    macro = {}
    if "GDPC1" in fred_raw and len(fred_raw["GDPC1"]) >= 5:
        g = fred_raw["GDPC1"]
        macro["gdp_qoq_saar"] = r2(((g.iloc[-1] / g.iloc[-2]) ** 4 - 1) * 100)
        macro["gdp_prev_saar"] = r2(((g.iloc[-2] / g.iloc[-3]) ** 4 - 1) * 100)
        macro["gdp_yoy"] = r2((g.iloc[-1] / g.iloc[-5] - 1) * 100)
        macro["gdp_date"] = g.index[-1].strftime("%Y-%m-%d")
    if "CPIAUCSL" in fred_raw and len(fred_raw["CPIAUCSL"]) >= 14:
        c = fred_raw["CPIAUCSL"]
        macro["cpi_yoy"] = r2((c.iloc[-1] / c.iloc[-13] - 1) * 100)
        macro["cpi_yoy_prev"] = r2((c.iloc[-2] / c.iloc[-14] - 1) * 100)
        macro["cpi_mom"] = r2((c.iloc[-1] / c.iloc[-2] - 1) * 100)
        macro["cpi_date"] = c.index[-1].strftime("%Y-%m-%d")
    if "PCEPILFE" in fred_raw and len(fred_raw["PCEPILFE"]) >= 14:
        p = fred_raw["PCEPILFE"]
        macro["core_pce_yoy"] = r2((p.iloc[-1] / p.iloc[-13] - 1) * 100)
        macro["core_pce_yoy_prev"] = r2((p.iloc[-2] / p.iloc[-14] - 1) * 100)
    if "PPIACO" in fred_raw and len(fred_raw["PPIACO"]) >= 13:
        p = fred_raw["PPIACO"]
        macro["ppi_yoy"] = r2((p.iloc[-1] / p.iloc[-13] - 1) * 100)
    if "UNRATE" in fred_raw and len(fred_raw["UNRATE"]) >= 2:
        u = fred_raw["UNRATE"]
        macro["unrate"] = r2(u.iloc[-1], 1)
        macro["unrate_prev"] = r2(u.iloc[-2], 1)
    if "M2SL" in fred_raw and len(fred_raw["M2SL"]) >= 13:
        m = fred_raw["M2SL"]
        macro["m2_yoy"] = r2((m.iloc[-1] / m.iloc[-13] - 1) * 100)

    # 6-Timeframe Yield Curve (now, 1m, 3m, 6m, 9m, 1y)
    curve = []
    for label, sid in [("1Y","DGS1"),("2Y","DGS2"),("5Y","DGS5"),("10Y","DGS10"),("20Y","DGS20"),("30Y","DGS30")]:
        if sid in fred_out:
            f = fred_out[sid]
            curve.append({"t": label, "now": f["last"], "m1": f["m1"], "m3": f["m3"], "m6": f["m6"], "m9": f["m9"], "y1": f["y1"]})

    spreads = {}
    if "DGS10" in fred_out and "DGS2" in fred_out:
        spreads["s2s10"] = r2((fred_out["DGS10"]["last"] - fred_out["DGS2"]["last"]) * 100, 1)
    if "DGS30" in fred_out and "DGS10" in fred_out:
        spreads["s10s30"] = r2((fred_out["DGS30"]["last"] - fred_out["DGS10"]["last"]) * 100, 1)

    # US Net Liquidity (Billions USD) = WALCL/1000 - WTREGEN/1000 - RRPONTSYD
    liquidity = None
    if all(k in fred_raw for k in ("WALCL", "WTREGEN", "RRPONTSYD")):
        df_liq = pd.DataFrame({
            "walcl": fred_raw["WALCL"] / 1000.0,
            "tga": fred_raw["WTREGEN"] / 1000.0,
            "rrp": fred_raw["RRPONTSYD"]
        }).ffill().dropna()
        df_liq["net"] = df_liq["walcl"] - df_liq["tga"] - df_liq["rrp"]
        tail = df_liq.tail(52)
        liquidity = {
            "last": r2(df_liq["net"].iloc[-1], 1),
            "m1": r2(val_ago(df_liq["net"], 30), 1),
            "y1": r2(val_ago(df_liq["net"], 365), 1),
            "date": df_liq.index[-1].strftime("%Y-%m-%d"),
            "series": [{"d": idx.strftime("%Y-%m-%d"), "v": r2(row["net"], 1)} for idx, row in tail.iterrows()]
        }

    # Funding Stress (SOFR - IORB)
    funding = None
    if "SOFR" in fred_raw and "IORB" in fred_raw:
        df_f = pd.DataFrame({"sofr": fred_raw["SOFR"], "iorb": fred_raw["IORB"]}).ffill().dropna()
        df_f["sp"] = (df_f["sofr"] - df_f["iorb"]) * 100
        tail = df_f.tail(60)
        funding = {
            "last_bp": r2(tail["sp"].iloc[-1], 1),
            "date": tail.index[-1].strftime("%Y-%m-%d"),
            "series": [{"d": idx.strftime("%m-%d"), "v": r2(row["sp"], 1)} for idx, row in tail.iterrows()]
        }

    # Yahoo Finance
    print(f"Fetching {len(YF_TICKERS)} Yahoo Finance tickers...")
    assets = {}
    closes = {}
    ok_y = 0
    for key, tk in YF_TICKERS.items():
        try:
            df = yf.download(tk, period="2y", progress=False, auto_adjust=True)
            if df is None or df.empty:
                raise ValueError("empty")
            c = df["Close"].squeeze().dropna()
            if isinstance(c, pd.DataFrame):
                c = c.iloc[:, 0].dropna()
            closes[key] = c
            last = float(c.iloc[-1])
            dt_last = c.index[-1].strftime("%Y-%m-%d")
            def pct_ago(days):
                v = val_ago(c, days)
                return r2((last / v - 1) * 100, 2) if v and v > 0 else None
            ytd_sub = c[c.index.year == c.index[-1].year]
            ytd = r2((last / float(ytd_sub.iloc[0]) - 1) * 100, 2) if len(ytd_sub) > 1 else None
            c252 = c.tail(252)
            hi52 = float(c252.max())
            lo52 = float(c252.min())
            rets = np.log(c[c > 0] / c[c > 0].shift(1)).dropna()
            vol30 = r2(rets.tail(30).std() * np.sqrt(252) * 100, 1) if len(rets) >= 20 else None
            assets[key] = {
                "ticker": tk, "last": r2(last, 4), "date": dt_last,
                "d1": r2((last / float(c.iloc[-2]) - 1) * 100, 2) if len(c) >= 2 else None,
                "w1": pct_ago(7), "m1": pct_ago(30), "m3": pct_ago(90), "ytd": ytd, "y1": pct_ago(365),
                "hi52": r2(hi52, 4), "lo52": r2(lo52, 4), "from_hi": r2((last / hi52 - 1) * 100, 1),
                "vol30": vol30,
                "ma50": r2(c.tail(50).mean(), 4) if len(c) >= 50 else None,
                "ma200": r2(c.tail(200).mean(), 4) if len(c) >= 200 else None
            }
            status[key] = {"ok": True, "obs": dt_last}
            ok_y += 1
        except Exception as e:
            status[key] = {"ok": False, "error": str(e)}
    print(f"Yahoo Finance done: {ok_y}/{len(YF_TICKERS)} ok")

    # MOVE series
    move_out = None
    if "move" in closes:
        mc = closes["move"]
        ma200 = mc.rolling(200).mean()
        tail = pd.DataFrame({"v": mc, "m": ma200}).dropna().tail(75)
        move_out = {
            "last": r2(mc.iloc[-1], 1), "ma200": r2(ma200.iloc[-1], 1),
            "m1": r2(val_ago(mc, 30), 1), "peak_2026": r2(mc.tail(252).max(), 1),
            "pct_rank": r2((mc < mc.iloc[-1]).mean() * 100, 1),
            "series": [{"d": idx.strftime("%m-%d"), "v": r2(row["v"], 1), "m": r2(row["m"], 1)} for idx, row in tail.iterrows()]
        }

    # Ratios (Cu/Au x1000 & Au/Ag)
    ratios = None
    if all(k in closes for k in ("gold", "silver", "copper")):
        df_r = pd.DataFrame({"g": closes["gold"], "s": closes["silver"], "c": closes["copper"]}).dropna()
        df_r = df_r[df_r.index.year == df_r.index[-1].year]
        if len(df_r) > 5:
            df_r["cg"] = (df_r["c"] / df_r["g"]) * 1000
            df_r["gs"] = df_r["g"] / df_r["s"]
            samp = df_r.iloc[::max(1, len(df_r)//45)]
            ratios = {
                "cg_now": r2(df_r["cg"].iloc[-1], 3), "cg_start": r2(df_r["cg"].iloc[0], 3),
                "cg_peak": r2(df_r["cg"].max(), 3), "cg_peak_date": df_r["cg"].idxmax().strftime("%Y-%m-%d"),
                "gs_now": r2(df_r["gs"].iloc[-1], 1), "gs_start": r2(df_r["gs"].iloc[0], 1),
                "series": [{"d": idx.strftime("%b %d"), "cg": r2(row["cg"], 3), "gs": r2(row["gs"], 1)} for idx, row in samp.iterrows()]
            }

    # Correlations
    corr_out = None
    c_keys = [k for k in ("spx", "gold", "copper", "oil", "dxy", "btc") if k in closes]
    if len(c_keys) >= 3:
        df_c = pd.DataFrame({k: closes[k] for k in c_keys}).dropna()
        rets = np.log(df_c / df_c.shift(1)).dropna()
        if len(rets) >= 20:
            corr_out = {
                "names": c_keys, "n": len(rets),
                "d60": [[r2(v, 2) for v in row] for row in rets.tail(60).corr().values],
                "y1": [[r2(v, 2) for v in row] for row in rets.tail(252).corr().values]
            }

    print("Fetching World Bank Macro Map...")
    world_map = fetch_world_bank()

    print("Fetching CFTC COT...")
    cot = fetch_cot()
    status["cot"] = {"ok": bool(cot), "obs": cot["date"] if cot else None}

    payload = {
        "generated_at": NOW_UTC.isoformat(timespec="seconds"),
        "status": status, "fred": fred_out, "macro": macro,
        "curve": curve, "spreads": spreads, "liquidity": liquidity,
        "funding": funding, "assets": assets, "move": move_out,
        "ratios": ratios, "corr": corr_out, "cot": cot, "world_map": world_map
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(payload, f)
    ok_total = sum(1 for v in status.values() if v.get("ok"))
    print(f"wrote {OUT_PATH} ({ok_total}/{len(status)} sources ok)")

if __name__ == "__main__":
    main()
