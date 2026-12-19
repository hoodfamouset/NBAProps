# NBA Prop Board

Free-data NBA player-prop and moneyline board. Python + pandas/scipy, SQLite, Streamlit UI.
No paid APIs.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py          # pick "Demo (synthetic)" in the sidebar to try it offline
python -m pytest              # model / DB / parser tests
```

Live workflow: open the app. It pulls Kalshi's open NBA markets for the slate date (Eastern time),
loads game logs for the most-traded players (default 40, adjustable), runs the model and fills the
board on its own. Tap **Refresh picks** to re-run. "What was loaded" explains anything missing.
PrizePicks: paste lines into the sidebar box, one per line (`Jalen Brunson, Points, 27.5` or
`Nikola Jokic Rebs+Asts 20.5`), then tap Refresh picks. PrizePicks has no per-side odds, so "edge" is
measured against an adjustable break-even % (default 57.7%, roughly a 2-pick 3x entry; check your own
payout). Unsupported stats such as Fantasy Score are skipped and listed under "What was loaded".
Optionally add sportsbook lines via CSV (`player,stat,line,over_odds,under_odds`, American odds) or the
manual table. Then **Save this board to history**, and settle picks later in **Settle picks**
(enter the actual stat and it decides Win/Loss/Push, or click the result).

Demo mode uses made-up players and writes to `nba_demo.db`, never to the real record (`nba_board.db`).

## Layout

| File | Role |
|---|---|
| `nba_board/model.py` | Weighted projection, Normal / NegBin / Poisson, Over/Under/Push, minutes adjustment, low-sample handling |
| `nba_board/pipeline.py` | Evaluates lines, picks the top 6, builds moneyline recommendations |
| `nba_board/odds.py` | Kalshi public market data, CSV/manual lines |
| `nba_board/data.py` | `nba_api` game logs + team ratings, cached daily under `.cache/` |
| `nba_board/db.py` | Append-only pick history, settlement, performance summary |
| `nba_board/views.py` | Table formatting |
| `app.py` | Streamlit board |

## Model details

- **Projection:** last 5 games 30%, games 6-10 18%, 11-20 16%, 21-30 10%, games 31+ 14%, season
  median 12%. The season median uses the latest season only; the history can span two seasons.
- **Missing-data rule:** all six components must be computable. If any window is empty
  (e.g. fewer than 31 games of history) the prop is **ineligible**, shown under "Excluded" with the
  missing windows named. Weights are never redistributed. Fewer than 5 games in the 31+ window is flagged
  "thin history" and kept off the top 6 unless you tick "Allow low-sample props".
- **Minutes:** Adjusted = Weighted x Minutes Ratio, ratio = expected / projected minutes, clipped to
  0.65-1.35. No override, no adjustment. Only the mean is adjusted; variance is not rescaled.
- **Variance:** sample variance of the last 20 games (x(1 + 3/n) inflation only if fewer than 20 exist);
  SD floored at 0.5.
- **Distributions:** Normal for PTS, PRA, PR, PA, RA (continuity correction, since stats are integers).
  REB, AST, 3PM, STL, BLK, TOV use Negative Binomial with r = mean^2 / (var - mean) when
  var > 1.02 x mean, otherwise Poisson.
- **Probabilities:** 21.5 -> Over = P(X>=22), Under = P(X<=21). A whole-number line such as 22 ->
  Over = P(X>=23), Under = P(X<=21), Push = P(X=22). Over + Under + Push = 1. Picks are ranked by P(win).
- **Top 6:** at most one entry per (player, stat).
- **Recommendation vs projection:** the model produces probabilities; "edge" (model minus market
  price) is shown for context but does not change the ranking.
- **Moneylines:** deliberately simple: Normal on the point margin using blended season / last-15
  point differential, +2.5 home court, SD 12. A pick is "recommended" (and saved) only with >= 3 pts
  of edge over the Kalshi price; otherwise it is shown as a lean.

## Things to verify before relying on it

These were written from Kalshi's docs and search results, not tested against live responses
(the build environment could not reach Kalshi or NBA.com):

1. **Kalshi player-market titles.** `parse_player_market` expects `yes_sub_title` like
   `"Player Name: 25+"` and treats Yes as Over (N - 0.5). Unparseable rows are skipped, so a format
   mismatch shows up as "0 player lines", not wrong numbers.
2. **Kalshi series names.** `KXNBAGAME` and `KXNBAPTS` are confirmed to exist; `KXNBAREB`, `KXNBAAST`,
   `KXNBA3PT` are guesses (edit `PLAYER_SERIES` in `odds.py`).
3. **Home/away order** in Kalshi event tickers is assumed to be `AWAY HOME`. It drives the
   home-court term in the moneyline model.
4. **Kalshi team codes** are assumed to match NBA tricodes (used to join to `nba_api` team ratings).
   Unmatched teams are skipped.
5. Kalshi prices are the ask for the side you would buy; fees are not included in "edge".
6. `nba_api` calls hit stats.nba.com, which can block cloud IPs; run locally.

## Not built (per spec / scope)

FastAPI layer (the Streamlit app calls the Python modules directly), auto-settlement from box scores
(manual entry, with a result-from-actual helper), correlation between legs, calibration metrics.
