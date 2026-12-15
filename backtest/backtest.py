"""One-day backtest of agent.py's own rankings: pick on Day 1, score on Day 2."""
import pandas as pd
d1 = pd.read_csv("day1_2026-11-25.csv"); d2 = pd.read_csv("day2_2026-11-26.csv")
m = d1.merge(d2[["CODE", "CLOSEP"]], on="CODE", suffixes=("_D1", "_D2"))
m["RET_PCT"] = (m["CLOSEP_D2"] / m["CLOSEP_D1"] - 1) * 100
traded = m[m["TRADE"] > 0]
sets = {  # same sort keys as compute_market_summary() in agent.py
  "Top 5 gainers (momentum)": traded.sort_values(["PCT_CHANGE", "VALUE_MN"], ascending=[False, False]).head(5),
  "Top 5 turnover leaders": m.sort_values("VALUE_MN", ascending=False).head(5),
  "Top 5 losers (contrarian check)": traded.sort_values(["PCT_CHANGE", "VALUE_MN"], ascending=[True, False]).head(5),
}
bench = m["RET_PCT"].mean(); bench_hit = (m["RET_PCT"] > 0).mean() * 100
out = ["# One-day backtest: picks from 2026-11-25, scored on 2026-11-26\n",
       "Rule: agent.py has no buy/sell scoring, so the picks are its own Day 1 rankings from "
       "compute_market_summary() (gainers: % change then turnover; turnover leaders: VALUE_MN). "
       "Return = Day 2 close / Day 1 close - 1. Hit = return > 0. Equal weight, no costs.\n",
       f"**Benchmark, equal-weight all {len(m)} stocks:** avg {bench:+.2f}%, {bench_hit:.0f}% of stocks up "
       f"({(m.RET_PCT>0).sum()} up, {(m.RET_PCT<0).sum()} down, {(m.RET_PCT==0).sum()} flat)\n"]
rows = []
for name, s in sets.items():
    avg = s["RET_PCT"].mean(); hits = (s["RET_PCT"] > 0).sum()
    rows.append((name, hits, avg))
    out.append(f"## {name}\nHit rate {hits}/5 | avg {avg:+.2f}% | vs benchmark {avg-bench:+.2f} pts\n")
    out.append("| Code | D1 % chg | D1 value (mn) | D1 close | D2 close | Return |\n|---|---|---|---|---|---|")
    for _, r in s.iterrows():
        out.append(f"| {r.CODE} | {r.PCT_CHANGE:+.2f}% | {r.VALUE_MN:,.2f} | {r.CLOSEP_D1:,.2f} | {r.CLOSEP_D2:,.2f} | {r.RET_PCT:+.2f}% |")
    out.append("")
out.append("## Caveat\nThis is one day, five stocks per list, 35-stock universe. That is far too little to be "
           "statistically meaningful; a single stock's move swings the average. Treat it as a smoke test of "
           "the method, not evidence that any rule works. Repeat over many days (ideally months) before drawing conclusions.\n")
open("results_2026-11-25_to_26.md", "w").write("\n".join(out))
m.to_csv("returns_all_stocks.csv", index=False, columns=["CODE","PCT_CHANGE","VALUE_MN","CLOSEP_D1","CLOSEP_D2","RET_PCT"])
print("\n".join(out))
