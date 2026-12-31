"""
prediction_engine.py - Trains and tests prediction models, and hides their output until it has earned trust.

    python prediction_engine.py              # writes data/model_validation.json

Two questions per horizon (5 and 20 sessions): will the share rise, and will it beat DSEX? Models: logistic
regression, random forest and gradient-boosted trees (scikit-learn's histogram version, the same method as
LightGBM), plus ridge regression for the size of the return. Each is tested walk-forward: train on the past,
leave a gap as long as the horizon so no label overlaps the test, calibrate on the latest training days, then
predict sessions the model has never seen. The benchmark is the past base rate.

Probabilities are published only when investment_rules.PUBLISH_* are all met. scikit-learn is optional:
without it, everything else in the project still works.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import investment_rules as rules
import market_view as mv

VALIDATION_JSON = mv.DATA_DIR / "model_validation.json"
FEATURES = {
    "r1": "1-session return", "r3": "3-session return", "r7": "7-session return", "rel7": "7-session return against DSEX", "vol_ratio": "Volume against average",
    "turnover_accel": "Turnover acceleration", "rsi": "RSI", "bb_position": "Position in Bollinger band", "atr_pct": "Average true range",
    "volatility": "Volatility", "illiquidity": "Price impact of trading", "from_high30": "Distance from 30-session high", "sma20_slope": "20-session trend",
}


def dataset(panel, horizon: int) -> pd.DataFrame:
    """One row per stock and session. Features end that day; the label starts the next session."""
    cols = {k: panel.f[k].stack(future_stack=True) for k in FEATURES}
    d = pd.DataFrame(cols)
    d["ret"], d["liquid"] = panel.forward(horizon).stack(future_stack=True), panel.f["turnover20"].stack(future_stack=True)
    d["traded"] = panel.traded.stack(future_stack=True)
    d.index.names = ["date", "code"]
    d = d.reset_index()
    d["excess"] = d["ret"] - d["date"].map(panel.forward_index(horizon))
    d = d[d["traded"].astype(bool) & (d["liquid"] >= rules.MIN_AVG_TURNOVER_MN)].drop(columns=["traded", "liquid"])
    return d.dropna(subset=["rsi", "r7", "vol_ratio"])


def _models():
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {
        "Logistic regression": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=500, class_weight="balanced")),
        "Random forest": lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(150, max_depth=5, min_samples_leaf=40, class_weight="balanced_subsample", n_jobs=2, random_state=7)),
        "Gradient-boosted trees": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=120, min_samples_leaf=60, l2_regularization=1.0, random_state=7),
    }


def folds(dates: list[str], horizon: int, train_min: int, step: int) -> list[tuple[list[str], list[str], list[str]]]:
    """(train, calibration, test) dates in time order, with `horizon` + 1 sessions left out before each test block and before calibration."""
    out, gap = [], horizon + 1
    for start in range(train_min + gap, len(dates), step):
        past = dates[:start - gap]
        n = max(2, len(past) // 5)
        train, cal = past[:-(n + gap)], past[-n:]
        if len(train) >= 3:
            out.append((train, cal, dates[start:start + step]))
    return out


def calibration_error(p: np.ndarray, y: np.ndarray, bins: int = 10) -> tuple[float, list[dict]]:
    edges = np.clip((p * bins).astype(int), 0, bins - 1)
    table = [{"predicted": float(p[edges == b].mean()), "actual": float(y[edges == b].mean()), "count": int((edges == b).sum())} for b in range(bins) if (edges == b).any()]
    return sum(t["count"] * abs(t["predicted"] - t["actual"]) for t in table) / len(p), table


def evaluate(d: pd.DataFrame, horizon: int, sessions: int) -> dict:
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    d = d.dropna(subset=["ret", "excess"])
    dates, names = sorted(d["date"].unique()), list(FEATURES)
    # With a short history the windows shrink so the code can be exercised; the publishing rules still block the output.
    train_min = min(max(60, 3 * horizon), max(8, len(dates) // 2))
    plan = folds(dates, horizon, train_min, max(1, min(horizon, 10)))
    if not plan:
        return {"status": "waiting", "note": f"Needs more history: {sessions} sessions are stored and a {horizon}-session test needs a training period, a gap and a test period."}
    logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))).reshape(-1, 1)  # noqa: E731
    result: dict = {"targets": {}}
    for target, column in (("rise", "ret"), ("beat DSEX", "excess")):
        store = {name: [] for name in (*_models(), "Base rate")}
        truth, when = [], []
        for train, cal, test in plan:
            a, b, c = (d[d["date"].isin(x)] for x in (train, cal, test))
            ya, yb, yc = ((x[column] > 0).astype(int).to_numpy() for x in (a, b, c))
            if len(set(ya)) < 2 or len(set(yb)) < 2 or not len(c):
                continue
            truth.append(yc)
            when.append(c["date"].to_numpy())
            store["Base rate"].append(np.full(len(c), np.concatenate([ya, yb]).mean()))
            for name, make in _models().items():
                model = make().fit(a[names], ya)
                platt = LogisticRegression().fit(logit(model.predict_proba(b[names])[:, 1]), yb)
                store[name].append(platt.predict_proba(logit(model.predict_proba(c[names])[:, 1]))[:, 1])
        if not truth:
            continue
        y, t = np.concatenate(truth), np.concatenate(when)
        base = brier_score_loss(y, np.concatenate(store["Base rate"]))
        scores = {}
        for name, parts in store.items():
            p = np.concatenate(parts)
            ece, table = calibration_error(p, y)
            # Rank skill inside each day, so a good market day does not look like stock picking.
            daily = [roc_auc_score(y[t == day], p[t == day]) for day in np.unique(t) if 0 < y[t == day].mean() < 1]
            scores[name] = {"auc": float(np.mean(daily)) if daily and name != "Base rate" else 0.5, "accuracy": float(accuracy_score(y, p > 0.5)), "brier": float(brier_score_loss(y, p)),
                            "brier_skill": float(1 - brier_score_loss(y, p) / base), "calibration_error": float(ece), "calibration": table}
        best = max(_models(), key=lambda n: scores[n]["brier_skill"])
        s, blocks = scores[best], len(np.unique(t)) // horizon
        checks = {
            f"At least {rules.PUBLISH_MIN_SESSIONS[horizon]} sessions of prices (now {sessions})": sessions >= rules.PUBLISH_MIN_SESSIONS[horizon],
            f"At least {rules.PUBLISH_MIN_BLOCKS} separate test periods (now {blocks})": blocks >= rules.PUBLISH_MIN_BLOCKS,
            f"Better than the base rate (skill {s['brier_skill']:+.3f})": s["brier_skill"] > 0,
            f"Sorts winners from losers, AUC of {rules.PUBLISH_MIN_AUC} or more (now {s['auc']:.2f})": s["auc"] >= rules.PUBLISH_MIN_AUC,
            f"Calibration error of {rules.PUBLISH_MAX_ECE:.0%} or less (now {s['calibration_error']:.1%})": s["calibration_error"] <= rules.PUBLISH_MAX_ECE}
        result["targets"][target] = {"models": scores, "best": best, "test_rows": len(y), "test_days": len(np.unique(t)), "checks": checks, "publish": all(checks.values())}

    # Expected return: ridge against "the past average", on the last test block of each fold.
    err, naive, corr = [], [], []
    for train, cal, test in plan:
        a, c = d[d["date"].isin([*train, *cal])], d[d["date"].isin(test)]
        fill = a[names].median()
        fit = make_pipeline(StandardScaler(), Ridge(alpha=100)).fit(a[names].fillna(fill), a["ret"].clip(-30, 30))
        p = fit.predict(c[names].fillna(fill))
        err += list((c["ret"] - p) ** 2)
        naive += list((c["ret"] - a["ret"].mean()) ** 2)
        corr += [pd.Series(p[(c["date"] == day).to_numpy()]).corr(pd.Series(c.loc[c["date"] == day, "ret"].to_numpy()), method="pearson") for day in test if (c["date"] == day).sum() > 10]
    result["return_model"] = {"r2_out_of_sample": float(1 - np.mean(err) / np.mean(naive)), "average_daily_correlation": float(np.nanmean(corr)) if corr else None}

    # Explanation on the last fold: exact Shapley values of the logistic model, and permutation importance of the trees.
    from sklearn.inspection import permutation_importance
    train, cal, test = plan[-1]
    a, c = d[d["date"].isin([*train, *cal])], d[d["date"].isin(test)]
    ya, yc = (a["excess"] > 0).astype(int), (c["excess"] > 0).astype(int)
    if ya.nunique() == 2 and yc.nunique() == 2:
        line = _models()["Logistic regression"]().fit(a[names], ya)
        z = line[:-1].transform(c[names])
        shap = np.abs(line[-1].coef_[0] * (z - line[:-1].transform(a[names]).mean(axis=0))).mean(axis=0)
        tree = _models()["Gradient-boosted trees"]().fit(a[names], ya)
        perm = permutation_importance(tree, c[names], yc, scoring="roc_auc", n_repeats=5, random_state=7).importances_mean
        result["explanation"] = [{"feature": FEATURES[f], "shap_logistic": float(s_), "permutation_trees": float(p_)} for f, s_, p_ in zip(names, shap, perm)]
    publish = [t for t, r in result["targets"].items() if r["publish"]]
    result["status"] = "published" if publish else "not published"
    result["publish"] = publish
    result["note"] = "Validated and calibrated for: " + ", ".join(publish) + "." if publish else "Tested, but probabilities are not shown because the checks below are not all met."
    return result


def predict(panel, date: str, validation: dict) -> pd.DataFrame:
    """Calibrated probabilities for a date, only for targets that passed. Uncertainty is the spread between the three models."""
    from sklearn.linear_model import LogisticRegression
    out = pd.DataFrame(index=panel.codes)
    logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))).reshape(-1, 1)  # noqa: E731
    for n in rules.HORIZONS:
        for target in validation.get("horizons", {}).get(str(n), {}).get("publish", []):
            d = dataset(panel, n)
            now = d[d["date"] == date].set_index("code")
            past = d[(d["date"] < date)].dropna(subset=["ret", "excess"])
            column = "ret" if target == "rise" else "excess"
            days = sorted(past["date"].unique())
            k = max(2, len(days) // 5)
            a, b = past[past["date"].isin(days[:-(k + n + 1)])], past[past["date"].isin(days[-k:])]
            probs = {}
            for name, make in _models().items():
                m = make().fit(a[list(FEATURES)], a[column] > 0)
                platt = LogisticRegression().fit(logit(m.predict_proba(b[list(FEATURES)])[:, 1]), b[column] > 0)
                probs[name] = platt.predict_proba(logit(m.predict_proba(now[list(FEATURES)])[:, 1]))[:, 1]
            best = validation["horizons"][str(n)]["targets"][target]["best"]
            key = f"p{n}_{'rise' if target == 'rise' else 'beat'}"
            out[key] = pd.Series(probs[best], now.index)
            out[f"{key}_spread"] = pd.Series(np.ptp(list(probs.values()), axis=0), now.index)
    return out


def usual_range(panel, code: str, date: str, horizon: int) -> tuple[float, float] | None:
    """The middle 80% of past moves of this length: a description of history, not a forecast."""
    moves = (panel.close[code].pct_change(horizon, fill_method=None) * 100).loc[:date].dropna()
    return (float(moves.quantile(0.1)), float(moves.quantile(0.9))) if len(moves) >= 2 * horizon and len(moves) >= 15 else None


def load_validation() -> dict:
    return json.loads(VALIDATION_JSON.read_text(encoding="utf-8")) if VALIDATION_JSON.exists() else {}


def main() -> int:
    import agent
    from stock_scoring_engine import Engine
    if not rules.signals_enabled():
        print("Stock signals are off for this public copy, so the models were not tested.")
        return 0
    try:
        import sklearn
    except Exception as exc:  # noqa: BLE001 - Windows can also block the compiled files
        print(f"Skipped: scikit-learn is not usable here ({type(exc).__name__}). Install it to test the models.")
        return 0
    engine = Engine(agent.load_trades(), agent.load_news())
    panel = engine.panel
    result = {"as_of": panel.dates[-1], "sessions": len(panel.dates), "scikit_learn": sklearn.__version__, "horizons": {}}
    for n in rules.HORIZONS:
        result["horizons"][str(n)] = evaluate(dataset(panel, n), n, len(panel.dates))
    ready = predict(panel, panel.dates[-1], result)
    result["predictions"] = {c: {k: round(float(v), 3) for k, v in r.items() if v == v} for c, r in ready.iterrows() if r.notna().any()} if len(ready.columns) else {}
    VALIDATION_JSON.write_text(json.dumps(result, indent=1), encoding="utf-8")
    for n, r in result["horizons"].items():
        print(f"{n} sessions: {r['status']}. {r['note']}")
        for t, x in r.get("targets", {}).items():
            s = x["models"][x["best"]]
            print(f"   {t}: best {x['best']}, AUC {s['auc']:.3f}, Brier skill {s['brier_skill']:+.3f}, calibration error {s['calibration_error']:.3f}, {x['test_days']} test days")
    return 0


if __name__ == "__main__":
    sys.exit(main())
