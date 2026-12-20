name: Update data
on:
  schedule:
    - cron: '17 6-22 * * 1-5'   # hourly on weekdays, 06:17-22:17 UTC
    - cron: '17 */6 * * 0,6'    # every 6 hours at weekends (crypto)
  workflow_dispatch:            # lets you run it manually from the Actions tab
permissions:
  contents: write
concurrency:
  group: update-data
  cancel-in-progress: false
jobs:
  update:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.12'
          cache: pip
      - run: pip install -r requirements.txt
      - run: python scripts/update_data.py
        env:
          FRED_API_KEY: ${{ secrets.FRED_API_KEY }}
      - name: Commit the new data
        run: |
          git config user.name "macro-bot"
          git config user.email "macro-bot@users.noreply.github.com"
          git add docs/data.json
          git diff --staged --quiet || (git commit -m "Update data $(date -u '+%Y-%m-%d %H:%M UTC')" && git push)
