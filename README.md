# Macro Intelligence Terminal (self-updating)

A free dashboard that refreshes itself. A scheduled GitHub job downloads data, computes the statistics,
and saves `docs/data.json`. The page (`docs/index.html`) reads that file, so it is always current.

## What updates by itself
| Data | Source | How often |
|---|---|---|
| US macro (GDP, GNP, CPI, core PCE, PPI, unemployment, M2) | FRED (no key needed) | hourly (changes when FRED publishes) |
| Treasury curve, TIPS, breakevens, HY/IG spreads, NFCI, SOFR, IORB | FRED | hourly |
| Gold, silver, copper, oil, Brent, gas, BTC, ETH, indices, VIX, MOVE, DXY, FX | Yahoo Finance | hourly (weekdays), every 6h weekends |
| Returns, ratios, correlations, volatility, drawdowns, MOVE stats | computed | every run |
| CFTC COT (CME currency, Bitcoin, S&P futures) | CFTC public reporting API | every run, new data each Friday |
| Data-freshness panel | computed | every run |

## What you edit by hand (docs/manual/*.json)
Rate odds (`odds.json`), the Investing.com Fed Rate Monitor (`fedmon.json`), the event calendar (`calendar.json`),
central bank table (`central_banks.json`) and analyst notes (`notes.json`). Edit them on github.com (pencil icon),
commit, and the site updates in about a minute. There is no free, reliable feed for these.

## Setup (about 20 minutes, no coding)
1. Create a free account at github.com and a **new public repository** (public = unlimited free automation minutes). Name it e.g. `macro-terminal`.
2. Click **Add file → Upload files** and drag in everything from this folder (keep the folder structure: `.github`, `docs`, `scripts`, `requirements.txt`). Commit.
   (If the hidden `.github` folder is not uploaded, create the file `.github/workflows/update.yml` via **Add file → Create new file** and paste the contents.)
3. **Settings → Pages**: Source = *Deploy from a branch*, Branch = `main`, Folder = `/docs`. Save. Your site appears at `https://YOUR-NAME.github.io/macro-terminal/` after a minute.
4. **Actions tab → Update data → Run workflow** to run the first refresh now. Refresh the site: the freshness panel should show green dots.
5. Done. It then runs on its own (schedule is in `.github/workflows/update.yml`; change the `cron` lines to change the timing).

## If something fails
* Actions tab → click the failed run → read the log. Paste it to Claude and it can be fixed.
* If one source fails, its last good values are kept and marked stale; the page does not break.
* Yahoo Finance sometimes rate-limits cloud servers. If a ticker is missing, rerun later or tell Claude to switch it to another source.
* Missing Yahoo tickers appear as "n/a". The ticker list is at the top of `scripts/update_data.py` (`YF`).

## Limits (honest)
* Fed odds (CME FedWatch / Investing.com Fed Rate Monitor) block automatic downloads: update `fedmon.json` and `odds.json` by hand, or ask Claude for a futures-based calculation as phase 2.
* The calendar and notes are manual. Paid data (SNB/RBNZ odds, fund flows, hedge-fund positioning, order flow) is not included.
* `docs/data.json` was first built from the CSVs you uploaded to Claude, so the site works before the first run. Indices, FX, VIX and COT stay empty until the first live run.
* Not investment advice.

## Test locally
`pip install -r requirements.txt` then `python scripts/update_data.py` (live) or `python scripts/update_data.py --offline FOLDER_WITH_CSVS`.
Open `docs/index.html` through a local server (`python -m http.server -d docs`) so it can read the JSON files.
