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
                         params={"series_id": sid, "
