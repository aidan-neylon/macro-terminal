import os, re, json, math, calendar, datetime as dt
import requests
import numpy as np
import pandas as pd
import yfinance as yf

FRED_KEY = os.environ.get("FRED_API_KEY", "").strip()
CG_KEY = os.environ.get("COINGECKO_API_KEY", "").strip()
BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
OUT_PATH = os.path.join(BASE_DIR, "docs", "data.json")
CB_MANUAL_PATH = os.path.join(BASE_DIR, "docs", "manual", "central_banks.json")
PASSIVE_STATE_PATH = os.path.join(BASE_DIR, "docs", "passive_core_state.json")
NOW_UTC = dt.datetime.now(dt.timezone.utc)

FRED_SERIES = [
    "DGS1", "DGS2", "DGS5", "DGS10", "DGS20", "DGS30",
    "DFII10", "T10YIE", "BAMLH0A0HYM2", "BAMLC0A0CM", "NFCI",
    "M2SL", "UNRATE", "PCEPILFE", "CPIAUCSL", "CPILFESL",
    "PPIACO", "GDPC1", "GDP", "SOFR", "IORB", "EFFR",
    "WALCL", "WTREGEN", "RRPONTSYD",
    "PAYEMS", "ICSA", "RSAFS", "INDPRO", "GFDEGDQ188S"
]

REGIONAL_FRED = {
    "DEU": {
        "inflation": ("CP0000EZ19M086NEST", True, "FRED / Eurostat (Monthly)"),
        "unemployment": ("LRHUTTTTEZM156S", False, "FRED / Eurostat (Monthly)")
    }
}

# Official revised FOMC rate-decision schedule (Oct 2027 is strategy-only, no rate decision)
FOMC_MEETINGS = [
    (2027, 1, 27), (2027, 3, 17), (2027, 4, 28), (2027, 6, 9),
    (2027, 7, 28), (2027, 9, 15), (2027, 11, 17), (2028, 1, 26)
]
ZQ_MONTH_CODES = {
    1: "F", 2: "G", 3: "H", 4: "J", 5: "K", 6: "M",
    7: "N", 8: "Q", 9: "U", 10: "V", 11: "X", 12: "Z"
}

YF_TICKERS = {
    "gold": "GC=F", "silver": "SI=F", "copper": "HG=F", "oil": "CL=F",
    "brent": "BZ=F", "natgas": "NG=F", "btc": "BTC-USD", "eth": "ETH-USD",
    "move": "^MOVE", "vix": "^VIX",
    "spx": "^GSPC", "nasdaq": "^IXIC", "ndx": "^NDX", "dow": "^DJI",
    "russell": "^RUT", "rsp": "RSP", "spy": "SPY", "iwm": "IWM", "eem": "EEM",
    "qqq": "QQQ", "vtv": "VTV",
    "dxy": "DX-Y.NYB", "eurusd": "EURUSD=X", "usdjpy": "JPY=X",
    "gbpusd": "GBPUSD=X", "usdchf": "CHF=X",
    "eurostoxx": "^STOXX50E", "dax": "^GDAXI", "ftse": "^FTSE",
    "nikkei": "^N225", "hangseng": "^HSI", "shanghai": "000001.SS",
    "xlk": "XLK", "xlf": "XLF", "xlv": "XLV", "xle": "XLE",
    "xly": "XLY", "xlp": "XLP", "xli": "XLI", "xlb": "XLB",
    "xlu": "XLU", "xlre": "XLRE", "xlc": "XLC"
}

HIST_PRICE_KEYS = [
    "spx", "ndx", "russell", "rsp", "spy", "iwm", "eem",
    "eurostoxx", "dax", "ftse", "nikkei", "hangseng", "shanghai",
    "dxy", "eurusd", "gbpusd", "usdjpy", "usdchf",
    "gold", "silver", "copper", "oil", "brent", "natgas",
    "btc", "eth"
]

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

POLICY_RATES_BASE = [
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

BANK_TO_ISOS = [
    (["federal reserve", "fed"], ["USA"]),
    (["european central", "ecb"], ["DEU", "FRA", "ITA", "ESP", "NLD"]),
    (["bank of england", "boe"], ["GBR"]),
    (["swiss national", "snb"], ["CHE"]),
    (["bank of japan", "boj"], ["JPN"]),
    (["people's bank", "pboc", "china"], ["CHN"]),
    (["bank of canada", "boc"], ["CAN"]),
    (["reserve bank of australia", "rba"], ["AUS"]),
    (["new zealand", "rbnz"], ["NZL"])
]

# Passive Core v6.0 (Dev-A) Locked Target Matrix (% of 65% Passive Sleeve)
PASSIVE_PORTFOLIO_SHARE = 0.65
PASSIVE_TARGETS = {
    ("NORMAL", "GROWTH"):       {"VOO": 65.0, "QQQM": 30.0, "VTV": 5.0,  "CHF": 0.0,  "SGOV": 0.0,  "GLD": 0.0},
    ("NORMAL", "VALUE"):        {"VOO": 65.0, "QQQM": 5.0,  "VTV": 30.0, "CHF": 0.0,  "SGOV": 0.0,  "GLD": 0.0},
    ("CRISIS", "GROWTH"):       {"VOO": 34.6, "QQQM": 0.0,  "VTV": 11.5, "CHF": 21.5, "SGOV": 18.9, "GLD": 13.5},
    ("CRISIS", "VALUE"):        {"VOO": 34.6, "QQQM": 0.0,  "VTV": 11.5, "CHF": 21.5, "SGOV": 18.9, "GLD": 13.5},
    ("HALF_REENTRY", "GROWTH"): {"VOO": 47.5, "QQQM": 21.9, "VTV": 3.7,  "CHF": 10.8, "SGOV": 9.4,  "GLD": 6.7},
    ("HALF_REENTRY", "VALUE"):  {"VOO": 47.5, "QQQM": 3.7,  "VTV": 21.9, "CHF": 10.8, "SGOV": 9.4,  "GLD": 6.7},
}

def r2(v, d=2):
    if v is None or (isinstance(v, (float, np.floating)) and (math.isnan(v) or math.isinf(v))):
        return None
    return round(float(v), d)

def to_points(s, max_pts=None, dec=2):
    if s is None or len(s) == 0:
        return []
    s = s.dropna()
    if max_pts and len(s) > max_pts:
        s = s.tail(max_pts)
    return [{"d": idx.strftime("%Y-%m-%d"), "v": r2(val, dec)} for idx, val in s.items() if r2(val, dec) is not None]

def to_monthly(s):
    if s is None or len(s) == 0:
        return pd.Series(dtype=float)
    grp = s.dropna().groupby(s.dropna().index.to_period("M")).last()
    grp.index = grp.index.to_timestamp()
    return grp.sort_index()

def pct_chg_months(s, months=12, tol_days=40):
    if s is None or len(s) < 2:
        return pd.Series(dtype=float)
    s = s.dropna().sort_index()
    idx, vals = s.index, s.values
    out_d, out_v = [], []
    for i, d in enumerate(idx):
        target = d - pd.DateOffset(months=months)
        pos = idx.searchsorted(target, side="right") - 1
        if pos >= 0:
            prev_d = idx[pos]
            if abs((target - prev_d).days) <= tol_days and vals[pos] not in (0, None) and not math.isnan(vals[pos]):
                out_d.append(d)
                out_v.append((vals[i] / vals[pos] - 1.0) * 100.0)
    return pd.Series(out_v, index=pd.to_datetime(out_d))

def parse_rate_str(s):
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", str(s or ""))]
    if not nums:
        return None
    return r2((nums[0] + nums[1]) / 2.0, 3) if len(nums) >= 2 else r2(nums[0], 3)

def load_synced_policy_rates():
    by_iso = {
        c[0]: {"iso": c[0], "name": c[1], "region": REGIONS.get(c[0], "Other"), "val": c[2], "prev": c[3], "date": c[4]}
        for c in POLICY_RATES_BASE
    }
    src_date, fed_lower = None, None
    try:
        with open(CB_MANUAL_PATH, "r", encoding="utf-8") as f:
            cb = json.load(f)
        src_date = cb.get("updated")
        for b in cb.get("banks", []):
            bname = str(b.get("bank", "")).lower()
            nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", str(b.get("rate") or ""))]
            if not nums:
                continue
            rate_val = r2((nums[0] + nums[1]) / 2.0, 3) if len(nums) >= 2 else r2(nums[0], 3)
            if "federal reserve" in bname or bname.strip() == "fed":
                fed_lower = round(nums[0], 2)
            for keys, isos in BANK_TO_ISOS:
                if any(k in bname for k in keys):
                    for iso in isos:
                        if iso in by_iso:
                            by_iso[iso]["val"] = rate_val
                            if src_date:
                                by_iso[iso]["date"] = src_date
                    break
        print(f"Synced policy rates from central_banks.json (updated {src_date})")
    except Exception as e:
        print(f"Using fallback policy rates ({e})")
    return list(by_iso.values()), src_date, fed_lower

def zq_ticker(year, month):
    return f"ZQ{ZQ_MONTH_CODES[month]}{str(year)[-2:]}.CBT"

def fetch_fedwatch(fred_raw, fed_lower=None):
    """Computes live CME FedWatch / Investing.com probabilities from CBOT 30-Day Fed Funds Futures (ZQ)."""
    today = NOW_UTC.date()
    upcoming = [m for m in FOMC_MEETINGS if dt.date(*m) > today]
    if not upcoming:
        return None
    meeting_ym = {(y, m) for y, m, _ in FOMC_MEETINGS}

    needed = set()
    for y, m, _ in upcoming:
        needed.add((y, m))
        ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
        if (ny, nm) not in meeting_ym:
            needed.add((ny, nm))

    zq_prices, zq_dates = {}, {}
    for y, m in sorted(needed):
        tk = zq_ticker(y, m)
        try:
            df = yf.download(tk, period="10d", progress=False, auto_adjust=False)
            if df is None or df.empty:
                continue
            c = df["Close"]
            if isinstance(c, pd.DataFrame):
                c = c.iloc[:, 0]
            c = c.dropna()
            if not len(c):
                continue
            px = float(c.iloc[-1])
            if 80.0 < px < 100.0:
                zq_prices[(y, m)] = px
                zq_dates[(y, m)] = c.index[-1].strftime("%Y-%m-%d")
        except Exception:
            pass

    if not zq_prices:
        return None

    effr = float(fred_raw["EFFR"].iloc[-1]) if "EFFR" in fred_raw and len(fred_raw["EFFR"]) else None
    if fed_lower is None:
        fed_lower = round(math.floor((effr if effr is not None else 4.125) * 4.0) / 4.0, 2)
    r_start = effr if effr is not None else (fed_lower + 0.125)

    dist = {round(fed_lower, 2): 100.0}
    meetings_out = []
    latest_obs = max(zq_dates.values())

    for y, m, d in upcoming:
        ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
        days_in_m = calendar.monthrange(y, m)[1]
        r_end, used_tk, used_px = None, None, None

        if (ny, nm) not in meeting_ym and (ny, nm) in zq_prices:
            used_px = zq_prices[(ny, nm)]
            used_tk = zq_ticker(ny, nm)
            r_end = 100.0 - used_px
        elif (y, m) in zq_prices and days_in_m > d:
            used_px = zq_prices[(y, m)]
            used_tk = zq_ticker(y, m)
            r_avg = 100.0 - used_px
            r_end = (days_in_m / (days_in_m - d)) * (r_avg - (d / days_in_m) * r_start)
        else:
            break

        delta = r_end - r_start
        u = max(-4.0, min(4.0, delta / 0.25))

        new_dist = {}
        if u >= 0:
            k = int(math.floor(u))
            p_hi = u - k
            p_lo = 1.0 - p_hi
            for b, prob in dist.items():
                b_lo = round(b + 0.25 * k, 2)
                b_hi = round(b + 0.25 * (k + 1), 2)
                new_dist[b_lo] = new_dist.get(b_lo, 0.0) + prob * p_lo
                new_dist[b_hi] = new_dist.get(b_hi, 0.0) + prob * p_hi
            m_hike = round((p_hi if k == 0 else 1.0) * 100.0, 1)
            m_hold = round((p_lo if k == 0 else 0.0) * 100.0, 1)
            m_cut = 0.0
        else:
            au = -u
            k = int(math.floor(au))
            p_hi = au - k
            p_lo = 1.0 - p_hi
            for b, prob in dist.items():
                b_lo = round(b - 0.25 * k, 2)
                b_hi = round(b - 0.25 * (k + 1), 2)
                new_dist[b_lo] = new_dist.get(b_lo, 0.0) + prob * p_lo
                new_dist[b_hi] = new_dist.get(b_hi, 0.0) + prob * p_hi
            m_cut = round((p_hi if k == 0 else 1.0) * 100.0, 1)
            m_hold = round((p_lo if k == 0 else 0.0) * 100.0, 1)
            m_hike = 0.0

        dist = new_dist
        clean = {f"{b:.2f}": round(v, 1) for b, v in sorted(dist.items()) if v >= 0.1}
        tot = sum(clean.values())
        if clean and abs(tot - 100.0) > 0.01:
            top_k = max(clean, key=clean.get)
            clean[top_k] = round(clean[top_k] + (100.0 - tot), 1)

        meetings_out.append({
            "meeting": dt.date(y, m, d).strftime("%b %d, %Y"),
            "date": f"{y:04d}-{m:02d}-{d:02d}",
            "contract": used_tk,
            "future_price": r2(used_px, 3),
            "implied_rate": r2(r_end, 2),
            "hike": m_hike,
            "hold": m_hold,
            "cut": m_cut,
            "probs": clean
        })
        r_start = r_end

    if not meetings_out:
        return None
    print(f"CME FedWatch (ZQ futures) computed for {len(meetings_out)} FOMC meetings (obs {latest_obs})")
    return {
        "updated": latest_obs,
        "stale": False,
        "source": "Live CME 30-Day Fed Funds Futures (ZQ via Yahoo Finance · CME FedWatch methodology)",
        "current_range": f"{fed_lower:.2f}%–{fed_lower + 0.25:.2f}%",
        "effr": r2(effr, 2),
        "meetings": meetings_out
    }

def fetch_fred(sid):
    if FRED_KEY:
        try:
            url = f"https://api.stlouisfed.org/fred/series/observations?series_id={sid}&api_key={FRED_KEY}&file_type=json&observation_start=2018-01-01"
            r = requests.get(url, timeout=25)
            r.raise_for_status()
            obs = r.json().get("observations", [])
            rows = [(o["date"], float(o["value"])) for o in obs if o["value"] not in (".", "", None)]
            if rows:
                s = pd.Series([v for _, v in rows], index=pd.to_datetime([d for d, _ in rows])).sort_index()
                return s[~s.index.duplicated(keep="last")]
        except Exception as e:
            print(f"FRED API fallback to CSV for {sid}: {e}")
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    rows = []
    for line in r.text.splitlines()[1:]:
        parts = line.split(",")
        if len(parts) == 2 and parts[1] not in (".", ""):
            rows.append((parts[0], float(parts[1])))
    if not rows:
        raise ValueError("empty series")
    s = pd.Series([v for _, v in rows], index=pd.to_datetime([d for d, _ in rows])).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s[s.index >= "2018-01-01"]

def val_ago(s, days):
    target = s.index[-1] - pd.Timedelta(days=days)
    sub = s[s.index <= target]
    return float(sub.iloc[-1]) if len(sub) else None

def fetch_coingecko_global():
    url = "https://api.coingecko.com/api/v3/global"
    headers = {"Accept": "application/json", "User-Agent": "macro-terminal/1.0"}
    if CG_KEY:
        headers["x-cg-demo-api-key"] = CG_KEY
    r = requests.get(url, headers=headers, timeout=15)
    r.raise_for_status()
    d = r.json().get("data", {})
    mcap = d.get("total_market_cap", {}).get("usd")
    vol = d.get("total_volume", {}).get("usd")
    pcts = d.get("market_cap_percentage", {})
    ts = d.get("updated_at")
    updated = dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if ts else NOW_UTC.strftime("%Y-%m-%d %H:%M UTC")
    return {
        "total_mcap_b": r2(mcap / 1e9, 1) if mcap else None,
        "total_mcap_t": r2(mcap / 1e12, 2) if mcap else None,
        "total_vol_b": r2(vol / 1e9, 1) if vol else None,
        "mcap_chg_24h": r2(d.get("market_cap_change_percentage_24h_usd"), 2),
        "btc_dom": r2(pcts.get("btc"), 2),
        "eth_dom": r2(pcts.get("eth"), 2),
        "active_cryptos": d.get("active_cryptocurrencies"),
        "updated_at": updated,
        "obs_date": updated[:10]
    }

def fetch_world_bank(policy_countries, cb_src_date):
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
    src_lbl = f"central_banks.json ({cb_src_date}) + Baselines" if cb_src_date else "Central Bank Filings"
    out["rates"] = {"label": "Central Bank Policy Rate (%)", "source": src_lbl, "type": "Actual", "countries": policy_countries}
    return out

def fetch_cot():
    codes = {
        "S&P 500": "13874A", "Nasdaq 100": "209742", "US 10Y Note": "043602",
        "US Dollar (DXY)": "098662", "EUR": "099741", "JPY": "097741",
        "GBP": "096742", "Gold": "088691", "Silver": "084691",
        "Copper": "085692", "WTI Crude": "067651", "Bitcoin": "133741"
    }
    rows, rep_date = [], None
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

# ---------------------------------------------------------------------------
# Passive Core v6.0 (Dev-A) Execution Engine (reuses already-fetched series)
# ---------------------------------------------------------------------------
def _last_friday(year, month):
    last_day = calendar.monthrange(year, month)[1]
    d = dt.date(year, month, last_day)
    while d.weekday() != 4:
        d -= dt.timedelta(days=1)
    return d

def _next_month_end_friday(as_of):
    lf = _last_friday(as_of.year, as_of.month)
    if as_of <= lf:
        return lf
    ny, nm = (as_of.year + 1, 1) if as_of.month == 12 else (as_of.year, as_of.month + 1)
    return _last_friday(ny, nm)

def _next_quarter_end_friday(as_of):
    for m in (3, 6, 9, 12):
        lf = _last_friday(as_of.year, m)
        if as_of <= lf:
            return lf
    return _last_friday(as_of.year + 1, 3)

def compute_passive_core(closes, fred_raw, state_path=PASSIVE_STATE_PATH, as_of_override=None, persist=True):
    """
    Computes live Passive Core v6.0 (Dev-A) signals, regime state, and exact target weights.
    Reuses already-fetched `closes` and `fred_raw` (zero extra API calls).
    """
    spy = closes.get("spy")
    if spy is None or len(spy) < 200:
        return None

    as_of = as_of_override or spy.index[-1].date()
    spy_px = float(spy.iloc[-1])
    spy_200 = float(spy.rolling(200).mean().iloc[-1])
    spy_50_s = spy.rolling(50).mean()
    spy_50_now = float(spy_50_s.iloc[-1])
    spy_50_20d = float(spy_50_s.iloc[-21]) if len(spy_50_s) > 21 else spy_50_now
    spy_vs_200_pct = (spy_px / spy_200 - 1.0) * 100.0
    spy_above_200 = spy_px > spy_200

    # G1 — Equity Trend
    g1 = 1 if (spy_px > spy_200 and spy_50_now > spy_50_20d) else (-1 if (spy_px < spy_200 and spy_50_now < spy_50_20d) else 0)

    # G2 — Credit Spreads (FRED HY OAS & IG OAS)
    hy_s = fred_raw.get("BAMLH0A0HYM2")
    ig_s = fred_raw.get("BAMLC0A0CM")
    hy_bp = hy_4w_chg_bp = ig_bp = None
    g2 = 0
    d2_hy = False
    if hy_s is not None and len(hy_s):
        hy_bp = float(hy_s.iloc[-1]) * 100.0
        hy_13w = val_ago(hy_s, 91)
        hy_4w = val_ago(hy_s, 28)
        hy_13w_bp = (hy_13w * 100.0) if hy_13w is not None else hy_bp
        hy_4w_chg_bp = (hy_bp - hy_4w * 100.0) if hy_4w is not None else 0.0
        if ig_s is not None and len(ig_s):
            ig_bp = float(ig_s.iloc[-1]) * 100.0
            ig_13w = val_ago(ig_s, 91)
            ig_13w_bp = (ig_13w * 100.0) if ig_13w is not None else ig_bp
            if hy_bp <= hy_13w_bp and ig_bp <= ig_13w_bp and hy_bp < 500.0:
                g2 = 1
            elif (hy_bp > hy_13w_bp and ig_bp > ig_13w_bp) or hy_bp >= 500.0:
                g2 = -1
        else:
            g2 = 1 if (hy_bp <= hy_13w_bp and hy_bp < 500.0) else (-1 if (hy_bp > hy_13w_bp or hy_bp >= 500.0) else 0)
        d2_hy = (hy_bp > 600.0) or (hy_4w_chg_bp >= 150.0)

    # G3 — Economic Momentum (INDPRO YoY + ICSA 4W vs 52W)
    ip_s = fred_raw.get("INDPRO")
    ic_s = fred_raw.get("ICSA")
    ip_yoy_now = None
    ic_4w = ic_52w = None
    g3 = 0
    if ip_s is not None and len(ip_s) >= 16 and ic_s is not None and len(ic_s) >= 52:
        ip_yoy_s = pct_chg_months(ip_s, 12, 40)
        if len(ip_yoy_s) >= 4:
            ip_yoy_now = float(ip_yoy_s.iloc[-1])
            ip_yoy_3m = float(ip_yoy_s.iloc[-4])
            ic_4w = float(ic_s.rolling(4).mean().iloc[-1])
            ic_52w = float(ic_s.rolling(52).mean().iloc[-1])
            ip_up = (ip_yoy_now >= 0.0) and (ip_yoy_now >= ip_yoy_3m)
            ip_dn = (ip_yoy_now < 0.0) or (ip_yoy_now < ip_yoy_3m)
            if ip_up and ic_4w <= ic_52w:
                g3 = 1
            elif ip_dn and ic_4w > 1.10 * ic_52w:
                g3 = -1

    # G4 — Risk Appetite (EEM/SPY, IWM/SPY, RSP/SPY vs rising/falling 200D MA)
    up_cnt = dn_cnt = 0
    g4_detail = {}
    for sym in ("eem", "iwm", "rsp"):
        s_sym = closes.get(sym)
        if s_sym is None:
            continue
        df_r = pd.DataFrame({"a": s_sym, "b": spy}).dropna()
        if len(df_r) < 221:
            continue
        ratio = df_r["a"] / df_r["b"]
        ma200 = ratio.rolling(200).mean()
        r_now, m_now, m_20d = float(ratio.iloc[-1]), float(ma200.iloc[-1]), float(ma200.iloc[-21])
        if r_now > m_now and m_now > m_20d:
            up_cnt += 1
            g4_detail[sym.upper()] = "BULL"
        elif r_now < m_now and m_now < m_20d:
            dn_cnt += 1
            g4_detail[sym.upper()] = "BEAR"
        else:
            g4_detail[sym.upper()] = "NEUTRAL"
    g4 = 1 if up_cnt >= 2 else (-1 if dn_cnt >= 2 else 0)

    # G5 — Financial Conditions (Chicago Fed NFCI)
    nf_s = fred_raw.get("NFCI")
    nfci_now = nfci_4w_chg = None
    g5 = 0
    d2_nfci = False
    if nf_s is not None and len(nf_s):
        nfci_now = float(nf_s.iloc[-1])
        nf_4w = val_ago(nf_s, 28)
        nfci_4w_chg = (nfci_now - nf_4w) if nf_4w is not None else 0.0
        if nfci_now < 0.0 and nfci_4w_chg <= 0.0:
            g5 = 1
        elif nfci_now > 0.0 and nfci_4w_chg > 0.0:
            g5 = -1
        d2_nfci = (nfci_now > 0.50) or (nfci_4w_chg >= 0.30)

    macro_score = int(g1 + g2 + g3 + g4 + g5)

    # Rule 1 — Two-Domain Crisis Circuit Breaker (NO ^MOVE / NO SOFR)
    vix_s = closes.get("vix")
    vix_now = float(vix_s.iloc[-1]) if vix_s is not None and len(vix_s) else None
    d1_vix = (vix_now is not None) and (vix_now > 35.0)
    d1_spy = spy_px < 0.88 * spy_200
    domain1_hit = d1_vix or d1_spy
    domain2_hit = d2_hy or d2_nfci
    breaker_on = domain1_hit and domain2_hit

    # Rule 2 — Monthly Macro Style Gate (10Y Real Yield 13W > +15bp AND QQQ/VTV < 200D MA)
    dfii_s = fred_raw.get("DFII10")
    dfii_now = dfii_13w_chg_bp = None
    real_yield_rising = False
    if dfii_s is not None and len(dfii_s):
        dfii_now = float(dfii_s.iloc[-1])
        dfii_13w = val_ago(dfii_s, 91)
        dfii_13w_chg_bp = ((dfii_now - dfii_13w) * 100.0) if dfii_13w is not None else 0.0
        real_yield_rising = dfii_13w_chg_bp > 15.0

    qqq_s, vtv_s = closes.get("qqq"), closes.get("vtv")
    qv_now = qv_200 = qv_vs_200_pct = None
    qv_below_200 = False
    if qqq_s is not None and vtv_s is not None:
        df_qv = pd.DataFrame({"q": qqq_s, "v": vtv_s}).dropna()
        if len(df_qv) >= 200:
            qv = df_qv["q"] / df_qv["v"]
            qv_now = float(qv.iloc[-1])
            qv_200 = float(qv.rolling(200).mean().iloc[-1])
            qv_vs_200_pct = (qv_now / qv_200 - 1.0) * 100.0
            qv_below_200 = qv_now < qv_200

    live_style = "VALUE" if (real_yield_rising and qv_below_200) else "GROWTH"

    # Load persisted path-dependent state
    st = {"state": "NORMAL", "locked_style": live_style, "last_month_review": None, "last_quarter_review": None}
    if state_path and os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                st.update(loaded)
        except Exception:
            pass

    prev_state = st.get("state", "NORMAL")
    prev_style = st.get("locked_style", live_style)

    lf_cur = _last_friday(as_of.year, as_of.month)
    last_cal_day = calendar.monthrange(as_of.year, as_of.month)[1]
    # Month-end window: last Friday through end of month (or Thu before if last Friday is the final calendar day)
    in_me = (as_of >= lf_cur) or (lf_cur.day == last_cal_day and as_of == lf_cur - dt.timedelta(days=1))
    in_qe = (as_of.month in (3, 6, 9, 12)) and in_me

    ym_tag = as_of.strftime("%Y-%m")
    yq_tag = f"{as_of.year}-Q{(as_of.month - 1) // 3 + 1}"

    new_state = prev_state
    state_reason = "No state change"
    if breaker_on:
        new_state = "CRISIS"
        state_reason = "Immediate 2-Domain Crisis Circuit Breaker active"
    elif in_qe and st.get("last_quarter_review") != yq_tag:
        if prev_state == "NORMAL" and macro_score == -5:
            new_state = "CRISIS"
            state_reason = "Quarter-end Macro Score hit -5"
        elif prev_state == "CRISIS" and (macro_score >= -2 or spy_above_200):
            new_state = "HALF_REENTRY"
            state_reason = "Quarter-end Step 1 Re-entry (Breaker OFF & Score >= -2 or SPY > 200D MA)"
        elif prev_state == "HALF_REENTRY":
            if macro_score == -5:
                new_state = "CRISIS"
                state_reason = "Quarter-end relapsed to Score -5"
            elif macro_score >= -1 or spy_above_200:
                new_state = "NORMAL"
                state_reason = "Quarter-end Step 2 Full Re-entry (NORMAL)"

    # Style locks on month-end review (mid-month shows live preview without forcing early trades)
    active_style = live_style if (in_me or st.get("last_month_review") is None) else prev_style

    targets_passive = dict(PASSIVE_TARGETS[(new_state, active_style)])
    targets_total = {k: r2(v * PASSIVE_PORTFOLIO_SHARE, 2) for k, v in targets_passive.items()}

    if breaker_on and prev_state != "CRISIS":
        action = "IMMEDIATE_CRISIS_SHIFT"
        action_label = "RED ALERT: SHIFT TO CRISIS MODE IMMEDIATELY"
        severity = "danger"
    elif new_state != prev_state:
        action = "REBALANCE_MONTH_END"
        action_label = f"REGIME TRANSITION ({prev_state} -> {new_state}): REBALANCE NOW"
        severity = "warning"
    elif in_me:
        action = "REBALANCE_MONTH_END"
        action_label = (
            f"MONTH-END STYLE FLIP ({prev_style} -> {active_style})"
            if active_style != prev_style
            else "MONTH-END REVIEW: CHECK DRIFT (>= 5pp) & REBALANCE"
        )
        severity = "warning"
    else:
        action = "HOLD"
        action_label = "HOLD — NO ACTION REQUIRED"
        severity = "ok"

    if persist and state_path:
        os.makedirs(os.path.dirname(state_path), exist_ok=True)
        new_st = dict(st)
        new_st["state"] = new_state
        new_st["locked_style"] = active_style
        new_st["updated_at"] = as_of.isoformat()
        if in_me:
            new_st["last_month_review"] = ym_tag
        if in_qe:
            new_st["last_quarter_review"] = yq_tag
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(new_st, f, indent=2)

    nxt_me = _next_month_end_friday(as_of)
    nxt_qe = _next_quarter_end_friday(as_of)

    return {
        "strategy_version": "v6.0 (Dev-A)",
        "sleeve_share_pct": int(PASSIVE_PORTFOLIO_SHARE * 100),
        "as_of": as_of.isoformat(),
        "state": new_state,
        "prev_state": prev_state,
        "state_reason": state_reason,
        "active_style": active_style,
        "live_style_preview": live_style,
        "action": action,
        "action_label": action_label,
        "severity": severity,
        "is_month_end_window": in_me,
        "is_quarter_end_window": in_qe,
        "next_monthly_review": nxt_me.isoformat(),
        "days_to_monthly_review": (nxt_me - as_of).days,
        "next_quarterly_review": nxt_qe.isoformat(),
        "drift_band_pp": 5.0,
        "targets_passive_pct": targets_passive,
        "targets_total_portfolio_pct": targets_total,
        "macro_score": macro_score,
        "groups": {
            "G1_equity_trend": {"score": g1, "spy_px": r2(spy_px, 2), "spy_200ma": r2(spy_200, 2), "vs_200ma_pct": r2(spy_vs_200_pct, 2)},
            "G2_credit": {"score": g2, "hy_oas_bp": r2(hy_bp, 1), "hy_4w_chg_bp": r2(hy_4w_chg_bp, 1), "ig_oas_bp": r2(ig_bp, 1)},
            "G3_economy": {"score": g3, "indpro_yoy_pct": r2(ip_yoy_now, 2), "icsa_4w": r2(ic_4w, 0), "icsa_52w": r2(ic_52w, 0)},
            "G4_risk_appetite": {"score": g4, "ratios": g4_detail},
            "G5_nfci": {"score": g5, "nfci": r2(nfci_now, 3), "nfci_4w_chg": r2(nfci_4w_chg, 3)},
        },
        "breaker": {
            "active": breaker_on,
            "domain1_equity_hit": domain1_hit,
            "domain2_credit_hit": domain2_hit,
            "vix": r2(vix_now, 2),
            "vix_trigger": d1_vix,
            "spy_vs_200ma_pct": r2(spy_vs_200_pct, 2),
            "spy_crash_trigger": d1_spy,
            "hy_oas_bp": r2(hy_bp, 1),
            "hy_4w_chg_bp": r2(hy_4w_chg_bp, 1),
            "hy_trigger": d2_hy,
            "nfci": r2(nfci_now, 3),
            "nfci_4w_chg": r2(nfci_4w_chg, 3),
            "nfci_trigger": d2_nfci,
        },
        "style_gate": {
            "live_style": live_style,
            "dfii10_pct": r2(dfii_now, 2),
            "dfii10_13w_chg_bp": r2(dfii_13w_chg_bp, 1),
            "real_yield_rising": real_yield_rising,
            "qqq_vtv_ratio": r2(qv_now, 4),
            "qqq_vtv_200ma": r2(qv_200, 4),
            "qqq_vtv_vs_200ma_pct": r2(qv_vs_200_pct, 2),
            "qqq_vtv_below_200": qv_below_200,
        },
    }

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

    regional_live = {}
    for iso, specs in REGIONAL_FRED.items():
        regional_live[iso] = {}
        for metric, (sid, is_yoy, src_lbl) in specs.items():
            try:
                s = fetch_fred(sid)
                series = pct_chg_months(s, 12, 40) if is_yoy else s
                if len(series) >= 1:
                    obs_d = series.index[-1].strftime("%Y-%m-%d")
                    regional_live[iso][metric] = {
                        "val": r2(series.iloc[-1], 2),
                        "prev": r2(series.iloc[-2], 2) if len(series) > 1 else None,
                        "date": obs_d, "source": src_lbl
                    }
                    status[sid] = {"ok": True, "obs": obs_d}
            except Exception as e:
                status[sid] = {"ok": False, "error": str(e)}
                print(f"Regional FRED failed {sid}: {e}")

    macro, hist_macro = {}, {}

    if "GDPC1" in fred_raw and len(fred_raw["GDPC1"]) >= 5:
        g = fred_raw["GDPC1"]
        g_qoq = (((g / g.shift(1)) ** 4) - 1) * 100
        g_yoy = pct_chg_months(g, 12, 45)
        macro["gdp_qoq_saar"] = r2(g_qoq.iloc[-1])
        macro["gdp_prev_saar"] = r2(g_qoq.iloc[-2])
        macro["gdp_yoy"] = r2(g_yoy.iloc[-1]) if len(g_yoy) else None
        macro["gdp_date"] = g.index[-1].strftime("%Y-%m-%d")
        hist_macro["gdp_qoq"] = to_points(g_qoq, 16, 2)
        hist_macro["gdp_yoy"] = to_points(g_yoy, 16, 2)

    cpi_yoy_s = None
    if "CPIAUCSL" in fred_raw and len(fred_raw["CPIAUCSL"]) >= 13:
        c = fred_raw["CPIAUCSL"]
        cpi_yoy_s = pct_chg_months(c, 12, 40)
        cpi_mom_s = pct_chg_months(c, 1, 40)
        if len(cpi_yoy_s):
            macro["cpi_yoy"] = r2(cpi_yoy_s.iloc[-1])
            macro["cpi_yoy_prev"] = r2(cpi_yoy_s.iloc[-2]) if len(cpi_yoy_s) > 1 else None
            hist_macro["cpi_yoy"] = to_points(cpi_yoy_s, 36, 2)
        if len(cpi_mom_s):
            macro["cpi_mom"] = r2(cpi_mom_s.iloc[-1])
        macro["cpi_date"] = c.index[-1].strftime("%Y-%m-%d")

    if "CPILFESL" in fred_raw and len(fred_raw["CPILFESL"]) >= 13:
        cc = fred_raw["CPILFESL"]
        cc_yoy = pct_chg_months(cc, 12, 40)
        cc_mom = pct_chg_months(cc, 1, 40)
        if len(cc_yoy):
            macro["core_cpi_yoy"] = r2(cc_yoy.iloc[-1])
            macro["core_cpi_yoy_prev"] = r2(cc_yoy.iloc[-2]) if len(cc_yoy) > 1 else None
            hist_macro["core_cpi_yoy"] = to_points(cc_yoy, 36, 2)
        if len(cc_mom):
            macro["core_cpi_mom"] = r2(cc_mom.iloc[-1])

    if "PCEPILFE" in fred_raw and len(fred_raw["PCEPILFE"]) >= 13:
        p_yoy = pct_chg_months(fred_raw["PCEPILFE"], 12, 40)
        if len(p_yoy):
            macro["core_pce_yoy"] = r2(p_yoy.iloc[-1])
            macro["core_pce_yoy_prev"] = r2(p_yoy.iloc[-2]) if len(p_yoy) > 1 else None
            hist_macro["core_pce_yoy"] = to_points(p_yoy, 36, 2)

    if "PPIACO" in fred_raw and len(fred_raw["PPIACO"]) >= 13:
        ppi_yoy = pct_chg_months(fred_raw["PPIACO"], 12, 40)
        if len(ppi_yoy):
            macro["ppi_yoy"] = r2(ppi_yoy.iloc[-1])
            hist_macro["ppi_yoy"] = to_points(ppi_yoy, 36, 2)

    if "UNRATE" in fred_raw and len(fred_raw["UNRATE"]) >= 2:
        u = fred_raw["UNRATE"]
        macro["unrate"] = r2(u.iloc[-1], 1)
        macro["unrate_prev"] = r2(u.iloc[-2], 1)
        hist_macro["unrate"] = to_points(u, 36, 1)

    if "M2SL" in fred_raw and len(fred_raw["M2SL"]) >= 13:
        m_yoy = pct_chg_months(fred_raw["M2SL"], 12, 40)
        if len(m_yoy):
            macro["m2_yoy"] = r2(m_yoy.iloc[-1])
            hist_macro["m2_yoy"] = to_points(m_yoy, 36, 2)

    if "PAYEMS" in fred_raw and len(fred_raw["PAYEMS"]) >= 3:
        nfp = fred_raw["PAYEMS"].diff().dropna()
        macro["nfp_change"] = r2(nfp.iloc[-1], 0)
        macro["nfp_change_prev"] = r2(nfp.iloc[-2], 0)
        macro["nfp_date"] = nfp.index[-1].strftime("%Y-%m-%d")
        hist_macro["nfp_chg"] = to_points(nfp, 24, 0)

    if "ICSA" in fred_raw and len(fred_raw["ICSA"]) >= 2:
        ic = fred_raw["ICSA"] / 1000.0
        macro["icsa"] = r2(ic.iloc[-1], 1)
        macro["icsa_prev"] = r2(ic.iloc[-2], 1)
        macro["icsa_date"] = ic.index[-1].strftime("%Y-%m-%d")
        hist_macro["icsa"] = to_points(ic, 104, 1)

    if "RSAFS" in fred_raw and len(fred_raw["RSAFS"]) >= 13:
        rs = fred_raw["RSAFS"]
        rs_yoy = pct_chg_months(rs, 12, 40)
        rs_mom = pct_chg_months(rs, 1, 40)
        if len(rs_yoy):
            macro["retail_yoy"] = r2(rs_yoy.iloc[-1])
            macro["retail_yoy_prev"] = r2(rs_yoy.iloc[-2]) if len(rs_yoy) > 1 else None
            hist_macro["retail_yoy"] = to_points(rs_yoy, 36, 2)
        if len(rs_mom):
            macro["retail_mom"] = r2(rs_mom.iloc[-1])

    if "INDPRO" in fred_raw and len(fred_raw["INDPRO"]) >= 13:
        ip = fred_raw["INDPRO"]
        ip_yoy = pct_chg_months(ip, 12, 40)
        ip_mom = pct_chg_months(ip, 1, 40)
        if len(ip_yoy):
            macro["indpro_yoy"] = r2(ip_yoy.iloc[-1])
            macro["indpro_yoy_prev"] = r2(ip_yoy.iloc[-2]) if len(ip_yoy) > 1 else None
            hist_macro["indpro_yoy"] = to_points(ip_yoy, 36, 2)
        if len(ip_mom):
            macro["indpro_mom"] = r2(ip_mom.iloc[-1])

    if "GFDEGDQ188S" in fred_raw and len(fred_raw["GFDEGDQ188S"]) >= 2:
        gd = fred_raw["GFDEGDQ188S"]
        macro["debt_gdp"] = r2(gd.iloc[-1], 2)
        macro["debt_gdp_prev"] = r2(gd.iloc[-2], 2)
        macro["debt_gdp_date"] = gd.index[-1].strftime("%Y-%m-%d")
        hist_macro["debt_gdp"] = to_points(gd, 20, 2)

    if "NFCI" in fred_raw:
        hist_macro["nfci"] = to_points(fred_raw["NFCI"], 104, 3)

    for out_k, sid, dec in [("dgs10", "DGS10", 2), ("dgs2", "DGS2", 2), ("dfii10", "DFII10", 2), ("t10yie", "T10YIE", 2), ("hy_oas", "BAMLH0A0HYM2", 2)]:
        if sid in fred_raw:
            hist_macro[out_k] = to_points(fred_raw[sid].resample("W-FRI").last().dropna(), 104, dec)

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

    liquidity, df_liq_weekly = None, None
    if all(k in fred_raw for k in ("WALCL", "WTREGEN", "RRPONTSYD")):
        df_liq = pd.DataFrame({
            "walcl": fred_raw["WALCL"] / 1000.0,
            "tga": fred_raw["WTREGEN"] / 1000.0,
            "rrp": fred_raw["RRPONTSYD"]
        }).ffill().dropna()
        df_liq["net"] = df_liq["walcl"] - df_liq["tga"] - df_liq["rrp"]
        df_liq_weekly = df_liq["net"].resample("W-FRI").last().dropna()
        tail = df_liq_weekly.tail(104)
        liquidity = {
            "last": r2(df_liq["net"].iloc[-1], 1),
            "m1": r2(val_ago(df_liq["net"], 30), 1),
            "y1": r2(val_ago(df_liq["net"], 365), 1),
            "date": df_liq.index[-1].strftime("%Y-%m-%d"),
            "series": [{"d": idx.strftime("%Y-%m-%d"), "v": r2(val, 1)} for idx, val in tail.items()]
        }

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

    print(f"Fetching {len(YF_TICKERS)} Yahoo Finance tickers...")
    assets, closes, ok_y = {}, {}, 0
    for key, tk in YF_TICKERS.items():
        try:
            df = yf.download(tk, period="3y", progress=False, auto_adjust=True)
            if df is None or df.empty:
                raise ValueError("empty")
            c = df["Close"]
            if isinstance(c, pd.DataFrame):
                c = c.iloc[:, 0]
            c = c.dropna()
            if c.index.tz is not None:
                c.index = c.index.tz_localize(None)
            closes[key] = c
            last = float(c.iloc[-1])
            dt_last = c.index[-1].strftime("%Y-%m-%d")
            def pct_ago(days):
                v = val_ago(c, days)
                return r2((last / v - 1) * 100, 2) if v and v > 0 else None
            ytd_sub = c[c.index.year == c.index[-1].year]
            ytd = r2((last / float(ytd_sub.iloc[0]) - 1) * 100, 2) if len(ytd_sub) > 1 else None
            c252 = c.tail(252)
            hi52, lo52 = float(c252.max()), float(c252.min())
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

    hist_prices = {}
    for k in HIST_PRICE_KEYS:
        if k in closes:
            dec = 4 if k in ("eurusd", "gbpusd", "usdchf", "copper") else (3 if k == "natgas" else (2 if k in ("dxy", "usdjpy", "oil", "brent", "silver") else 1))
            wk = closes[k].resample("W-FRI").last().dropna()
            hist_prices[k] = to_points(wk, 104, dec)

    hist_cross = {}
    if "gold" in closes and "DFII10" in fred_raw:
        gw = closes["gold"].resample("W-FRI").last()
        rw = fred_raw["DFII10"].resample("W-FRI").last()
        df_gr = pd.DataFrame({"gold": gw, "real": rw}).ffill().dropna().tail(104)
        hist_cross["gold_vs_real"] = [{"d": idx.strftime("%Y-%m-%d"), "gold": r2(row["gold"], 1), "real": r2(row["real"], 2)} for idx, row in df_gr.iterrows()]

    if "btc" in closes and df_liq_weekly is not None:
        bw = closes["btc"].resample("W-FRI").last()
        df_bl = pd.DataFrame({"btc": bw, "liq": df_liq_weekly}).ffill().dropna().tail(104)
        hist_cross["btc_vs_liq"] = [{"d": idx.strftime("%Y-%m-%d"), "btc": r2(row["btc"], 0), "liq": r2(row["liq"], 1)} for idx, row in df_bl.iterrows()]

    if "oil" in closes and cpi_yoy_s is not None and len(cpi_yoy_s):
        om, cm = to_monthly(closes["oil"]), to_monthly(cpi_yoy_s)
        df_oc = pd.DataFrame({"oil": om, "cpi": cm}).dropna().tail(36)
        hist_cross["oil_vs_cpi"] = [{"d": idx.strftime("%Y-%m-%d"), "oil": r2(row["oil"], 2), "cpi": r2(row["cpi"], 2)} for idx, row in df_oc.iterrows()]

    if all(k in closes for k in ("rsp", "spy", "iwm")):
        df_b = pd.DataFrame({
            "rsp": closes["rsp"].resample("W-FRI").last(),
            "spy": closes["spy"].resample("W-FRI").last(),
            "iwm": closes["iwm"].resample("W-FRI").last()
        }).ffill().dropna().tail(104)
        if len(df_b) > 2:
            r_rsp = (df_b["rsp"] / df_b["spy"])
            r_iwm = (df_b["iwm"] / df_b["spy"])
            r_rsp = (r_rsp / r_rsp.iloc[0]) * 100.0
            r_iwm = (r_iwm / r_iwm.iloc[0]) * 100.0
            hist_cross["breadth"] = [{"d": idx.strftime("%Y-%m-%d"), "rsp_spy": r2(r_rsp.loc[idx], 2), "iwm_spy": r2(r_iwm.loc[idx], 2)} for idx in df_b.index]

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

    print("Fetching CoinGecko global crypto data...")
    crypto_global = None
    try:
        crypto_global = fetch_coingecko_global()
        status["coingecko_global"] = {"ok": True, "obs": crypto_global["obs_date"]}
    except Exception as e:
        status["coingecko_global"] = {"ok": False, "error": str(e)}
        print(f"CoinGecko failed: {e}")

    print("Syncing policy rates & fetching World Bank Macro Map...")
    policy_countries, cb_src_date, fed_lower = load_synced_policy_rates()
    world_map = fetch_world_bank(policy_countries, cb_src_date)

    print("Computing live CME FedWatch probabilities from ZQ futures...")
    fedwatch = None
    try:
        fedwatch = fetch_fedwatch(fred_raw, fed_lower)
        status["fedwatch_zq"] = {"ok": bool(fedwatch), "obs": fedwatch["updated"] if fedwatch else None}
    except Exception as e:
        status["fedwatch_zq"] = {"ok": False, "error": str(e)}
        print(f"FedWatch ZQ failed: {e}")

    print("Fetching CFTC COT...")
    cot = fetch_cot()
    status["cot"] = {"ok": bool(cot), "obs": cot["date"] if cot else None}

    print("Computing Passive Core v6.0 (Dev-A) signals & regime state...")
    passive_core = None
    try:
        passive_core = compute_passive_core(closes, fred_raw, state_path=PASSIVE_STATE_PATH, persist=True)
        status["passive_core"] = {"ok": bool(passive_core), "obs": passive_core["as_of"] if passive_core else None}
        if passive_core:
            print(f"Passive Core Dev-A: {passive_core['state']} | {passive_core['active_style']} | {passive_core['action']}")
    except Exception as e:
        status["passive_core"] = {"ok": False, "error": str(e)}
        print(f"Passive Core failed: {e}")

    payload = {
        "generated_at": NOW_UTC.isoformat(timespec="seconds"),
        "status": status, "fred": fred_out, "macro": macro,
        "regional_live": regional_live, "fedwatch": fedwatch,
        "curve": curve, "spreads": spreads, "liquidity": liquidity,
        "funding": funding, "assets": assets, "move": move_out,
        "ratios": ratios, "corr": corr_out, "cot": cot,
        "world_map": world_map, "crypto_global": crypto_global,
        "passive_core": passive_core,
        "history": {"prices": hist_prices, "macro": hist_macro, "cross": hist_cross}
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(payload, f)
    ok_total = sum(1 for v in status.values() if v.get("ok"))
    print(f"wrote {OUT_PATH} ({ok_total}/{len(status)} sources ok)")

if __name__ == "__main__":
    main()
