"""Step 8 - outcome classifier: pre-match home-win / draw / away-win, plus
over/under 2.5 goals, both-teams-to-score, and correct-score.

Features from `src/build_match_model_table.py` (run it first): goals-Elo and
xG-Elo (both updated across all competitions), home/away-split rolling form,
squad-value ratio, promoted flags, rest days, head-to-head.

The Poisson-Skellam model already builds a full scoreline probability grid on
the way to 1X2 (`_fit_grid`) - every other market here is just a different sum
over that same grid (`grid_1x2`, `grid_over_under`, `grid_btts`,
`grid_correct_score`), so they come almost for free once the goals/xG Poisson
fits exist.

Temporal split: train <= 2022-23, validate 2023-24 (calibration), test
2024-25 + 2025-26. 1X2 and O/U 2.5 are benchmarked against Bet365 closing odds
and a base-rate model; BTTS has no Bet365 line in football-data.co.uk's feed,
so it's reported unbenchmarked.

Run:  py -3.11 src/build_match_model_table.py
      py -3.11 src/train_outcome_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import model_metrics  # noqa: E402
from live.schema import normalize_team  # noqa: E402

PROC = ROOT / "data" / "processed"
LABELS = ["A", "D", "H"]

FEATURES = [
    "elo_diff", "xelo_diff", "elo_exp_h", "xelo_exp_h",
    "fh_pts", "fh_gf", "fh_ga", "fh_xgf", "fh_xga",
    "fa_pts", "fa_gf", "fa_ga", "fa_xgf", "fa_xga",
    "all_h_pts", "all_a_pts", "all_h_xgd", "all_a_xgd",
    "h_att", "a_att", "form_pts_gap",
    "xi_value_ratio", "xi_value_known", "age_gap", "days_rest_h", "days_rest_a",
    "promoted_h", "promoted_a", "h2h_h_pts",
    "h_momentum", "a_momentum",
]


def _ll(y, p) -> float:
    return log_loss(y, p, labels=LABELS)


def _order(clf, p):
    idx = [list(clf.classes_).index(c) for c in LABELS]
    return p[:, idx]


_H_FEATS = ["elo_diff", "xelo_diff", "elo_exp_h", "xelo_exp_h",
            "fh_xgf", "fa_xga", "fh_gf", "fa_ga", "fh_pts", "fa_pts",
            "all_h_xgd", "all_a_xgd", "all_h_pts", "xi_value_ratio",
            "h_att", "a_att", "promoted_h", "promoted_a", "days_rest_h", "h2h_h_pts",
            "h_momentum", "a_momentum"]
_A_FEATS = ["elo_diff", "xelo_diff", "elo_exp_h", "xelo_exp_h",
            "fa_xgf", "fh_xga", "fa_gf", "fh_ga", "fa_pts", "fh_pts",
            "all_a_xgd", "all_h_xgd", "all_a_pts", "xi_value_ratio",
            "a_att", "h_att", "promoted_a", "promoted_h", "days_rest_a", "h2h_h_pts",
            "a_momentum", "h_momentum"]
MAXG = 8


def fit_lambdas(tr, te, ytr_h, ytr_a, alpha=1e-2, w=None):
    """Fit home-goals and away-goals Poisson GLMs on tr, return the predicted
    (lh, la) - full-90-minute expected goals - for every row of te. Reused by
    _fit_grid below, and by live_win_prob.py's backtest (which needs the raw
    lambdas, not the pre-match grid, to re-convolve against a live state)."""
    def fit(cols, y):
        p = Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler()),
                      ("m", PoissonRegressor(alpha=alpha, max_iter=800))])
        p.fit(tr[cols], y, m__sample_weight=w)
        return p
    mh, ma = fit(_H_FEATS, ytr_h), fit(_A_FEATS, ytr_a)
    lh = np.clip(mh.predict(te[_H_FEATS]), 0.15, 6)
    la = np.clip(ma.predict(te[_A_FEATS]), 0.15, 6)
    return lh, la


def _fit_grid(tr, te, ytr_h, ytr_a, rho=-0.11, alpha=1e-2, w=None):
    """Fit home-goals and away-goals Poisson GLMs; return the full scoreline
    distribution P(i home goals, j away goals) for every row of te, as an
    (MAXG, MAXG, n) array, with a Dixon-Coles low-score tweak and normalised to
    sum to 1 per match. Every market (1X2, O/U, BTTS, correct score) is just a
    different sum over this one grid."""
    lh, la = fit_lambdas(tr, te, ytr_h, ytr_a, alpha=alpha, w=w)
    ph = poisson.pmf(np.arange(MAXG)[:, None], lh)   # (MAXG, n)
    pa = poisson.pmf(np.arange(MAXG)[:, None], la)
    grid = ph[:, None, :] * pa[None, :, :]           # (i, j, n)
    grid[0, 0] *= 1 - lh * la * rho
    grid[0, 1] *= 1 + lh * rho
    grid[1, 0] *= 1 + la * rho
    grid[1, 1] *= 1 - rho
    grid = np.clip(grid, 0, None)
    return grid / grid.sum((0, 1), keepdims=True)


def grid_1x2(grid: np.ndarray) -> np.ndarray:
    i = np.arange(grid.shape[0])[:, None, None]
    j = np.arange(grid.shape[1])[None, :, None]
    P = np.stack([
        np.where(i < j, grid, 0).sum((0, 1)),   # away
        np.where(i == j, grid, 0).sum((0, 1)),  # draw
        np.where(i > j, grid, 0).sum((0, 1)),   # home
    ], axis=1)
    return np.clip(P, 1e-6, None) / np.clip(P, 1e-6, None).sum(1, keepdims=True)


def grid_over_under(grid: np.ndarray, line: float = 2.5) -> np.ndarray:
    """[P(over line), P(under line)] - total-goals market, from the same grid."""
    i = np.arange(grid.shape[0])[:, None, None]
    j = np.arange(grid.shape[1])[None, :, None]
    over = np.where((i + j) > line, grid, 0).sum((0, 1))
    return np.clip(np.stack([over, 1 - over], axis=1), 1e-6, 1 - 1e-6)


def grid_btts(grid: np.ndarray) -> np.ndarray:
    """[P(both teams score), P(not)] - from the same grid."""
    i = np.arange(grid.shape[0])[:, None, None]
    j = np.arange(grid.shape[1])[None, :, None]
    yes = np.where((i >= 1) & (j >= 1), grid, 0).sum((0, 1))
    return np.clip(np.stack([yes, 1 - yes], axis=1), 1e-6, 1 - 1e-6)


CORRECT_SCORES = [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (2, 1), (1, 2),
                  (2, 2), (3, 0), (0, 3), (3, 1), (1, 3), (3, 2), (2, 3), (3, 3)]


def grid_correct_score(grid: np.ndarray) -> dict[str, np.ndarray]:
    """P(exact scoreline) for the common scorelines above, plus a catch-all
    'other' for anything wilder than 3-3 either way."""
    out = {f"{h}-{a}": grid[h, a] for h, a in CORRECT_SCORES}
    named = np.stack(list(out.values()), axis=1).sum(1)
    out["other"] = np.clip(1 - named, 0, None)
    return out


def poisson_probs(tr, te, ytr_h, ytr_a, rho=-0.11, alpha=1e-2, w=None):
    """P(A/D/H) for te - the 1X2 market read off `_fit_grid`."""
    return grid_1x2(_fit_grid(tr, te, ytr_h, ytr_a, rho=rho, alpha=alpha, w=w))


def _book(df: pd.DataFrame) -> pd.DataFrame | None:
    mf = pd.read_csv(PROC / "match_features.csv")
    cols = ["B365CH", "B365CD", "B365CA"] if "B365CH" in mf else ["B365H", "B365D", "B365A"]
    mf = mf.dropna(subset=cols)
    mf["k"] = (mf["season"] + "|" + pd.to_datetime(mf["Date"]).dt.strftime("%Y-%m-%d")
               + "|" + mf["HomeTeam"].map(normalize_team) + "|" + mf["AwayTeam"].map(normalize_team))
    inv = 1 / mf[cols].to_numpy()
    inv = inv / inv.sum(axis=1, keepdims=True)
    mf[["pH", "pD", "pA"]] = inv
    return mf.set_index("k")[["pA", "pD", "pH"]]


def _book_ou(df: pd.DataFrame) -> pd.DataFrame | None:
    """Bet365's over/under 2.5 goals line, closing preferred - the same
    normalise-the-vig treatment as `_book`, for the O/U benchmark."""
    mf = pd.read_csv(PROC / "match_features.csv")
    cols = ["B365C>2.5", "B365C<2.5"] if "B365C>2.5" in mf else ["B365>2.5", "B365<2.5"]
    if not set(cols).issubset(mf.columns):
        return None
    mf = mf.dropna(subset=cols)
    mf = mf[(mf[cols[0]] > 0) & (mf[cols[1]] > 0)]  # one row has a corrupted 0.0/0.0 odds pair
    mf["k"] = (mf["season"] + "|" + pd.to_datetime(mf["Date"]).dt.strftime("%Y-%m-%d")
               + "|" + mf["HomeTeam"].map(normalize_team) + "|" + mf["AwayTeam"].map(normalize_team))
    inv = 1 / mf[cols].to_numpy()
    inv = inv / inv.sum(axis=1, keepdims=True)
    mf[["p_over", "p_under"]] = inv
    return mf.set_index("k")[["p_over", "p_under"]]


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--hybrid", action="store_true",
                    help="add market-consensus opening odds as features")
    args = ap.parse_args()

    df = pd.read_csv(PROC / "match_model_table.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df["promoted_h"] = df["promoted_h"].fillna(0)
    df["promoted_a"] = df["promoted_a"].fillna(0)
    df = df.dropna(subset=["elo_diff", "fh_pts", "fa_pts"])

    feats = list(FEATURES)
    if args.hybrid:
        feats += ["mkt_pH", "mkt_pD", "mkt_pA"]
        print("[hybrid: + market opening odds]")
    globals()["FEATURES"] = feats

    tr = df[df["season"] <= "2022-23"]
    va = df[df["season"] == "2023-24"]
    te = df[df["season"].isin(["2024-25", "2025-26"])]
    print(f"train {len(tr)}  val {len(va)}  test {len(te)}")

    Xtr, ytr = tr[FEATURES], tr["FTR"]
    Xva, yva = va[FEATURES], va["FTR"]
    Xte, yte = te[FEATURES], te["FTR"]

    base = ytr.value_counts(normalize=True).reindex(LABELS).to_numpy()
    scores = {}  # -> model_metrics.json "outcome" section (docs + regression gate)

    def _score(name, y, p, acc=None):
        # --hybrid trains logreg / HGB with the market-odds features too, so in
        # that mode only the hybrid score (and the bookmaker reference) is its
        # own; the market-free scores come from the plain run
        if args.hybrid and name not in ("hybrid", "bookmaker"):
            return
        scores[name] = {"acc": model_metrics.r(accuracy_score(y, LABELS_pred(p)) if acc is None else acc),
                        "log_loss": model_metrics.r(_ll(y, p)), "n": int(len(y))}

    print(f"\n{'model':14}{'acc':>7}{'logloss':>10}")
    print(f"{'base-rate':14}{(yte == 'H').mean():7.3f}{_ll(yte, np.tile(base, (len(yte), 1))):10.3f}")
    _score("base_rate", yte, np.tile(base, (len(yte), 1)), acc=(yte == "H").mean())

    # hyperparameter search for both classifiers, selected on the VALIDATION
    # season only (2023-24) - same principle as the poisson rho/alpha tuning
    # below, never touching test. Previously both were hardcoded guesses.
    best_lr, best_lr_ll = None, 9.9
    for C in (0.1, 0.2, 0.3, 0.5, 1.0):
        m = Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler()), ("m", LogisticRegression(max_iter=4000, C=C))])
        m.fit(Xtr, ytr)
        ll = _ll(yva, _order(m, m.predict_proba(Xva)))
        if ll < best_lr_ll:
            best_lr, best_lr_ll = m, ll
    logreg = best_lr
    print(f"logreg tuned: C={logreg.named_steps['m'].C}  (val logloss {best_lr_ll:.3f})")

    best_hgb, best_hgb_ll, best_hgb_params = None, 9.9, None
    for max_depth in (2, 3):
        for lr in (0.02, 0.03, 0.05):
            for l2 in (1.0, 2.0, 4.0):
                for leaf in (20, 40, 60):
                    m = Pipeline([("imp", SimpleImputer(strategy="median")),
                                 ("m", HistGradientBoostingClassifier(
                                     max_depth=max_depth, learning_rate=lr, max_iter=600,
                                     l2_regularization=l2, min_samples_leaf=leaf, random_state=0))])
                    m.fit(Xtr, ytr)
                    ll = _ll(yva, _order(m, m.predict_proba(Xva)))
                    if ll < best_hgb_ll:
                        best_hgb, best_hgb_ll = m, ll
                        best_hgb_params = (max_depth, lr, l2, leaf)
    hgb = best_hgb
    print(f"hgb tuned: max_depth={best_hgb_params[0]} lr={best_hgb_params[1]} "
          f"l2={best_hgb_params[2]} min_leaf={best_hgb_params[3]}  (val logloss {best_hgb_ll:.3f})")

    preds, preds_va = {}, {}
    for name, clf in {"logreg": logreg, "hgb": hgb}.items():
        preds[name] = _order(clf, clf.predict_proba(Xte))
        preds_va[name] = _order(clf, clf.predict_proba(Xva))
        print(f"{name:14}{accuracy_score(yte, LABELS_pred(preds[name])):7.3f}{_ll(yte, preds[name]):10.3f}")
        _score(name, yte, preds[name])

    # recency weight: half-life ~2 seasons
    age_days = (tr["Date"].max() - tr["Date"]).dt.days.to_numpy()
    wt = 0.5 ** (age_days / 730)

    # tune rho + alpha on the validation season
    best = (None, 9.9)
    for rho in (-0.16, -0.13, -0.11, -0.08, -0.05):
        for alpha in (1e-3, 1e-2, 5e-2):
            pv = poisson_probs(tr, va, tr["FTHG"].astype(float), tr["FTAG"].astype(float),
                               rho=rho, alpha=alpha, w=wt)
            ll = _ll(yva, pv)
            if ll < best[1]:
                best = ((rho, alpha), ll)
    rho, alpha = best[0]
    print(f"poisson tuned: rho={rho} alpha={alpha}  (val logloss {best[1]:.3f})")

    preds["poisson"] = poisson_probs(tr, te, tr["FTHG"].astype(float), tr["FTAG"].astype(float),
                                     rho=rho, alpha=alpha, w=wt)
    preds_va["poisson"] = poisson_probs(tr, va, tr["FTHG"].astype(float), tr["FTAG"].astype(float),
                                        rho=rho, alpha=alpha, w=wt)
    print(f"{'poisson':14}{accuracy_score(yte, LABELS_pred(preds['poisson'])):7.3f}"
          f"{_ll(yte, preds['poisson']):10.3f}")
    _score("poisson", yte, preds["poisson"])

    # a second Poisson fitted to xG (a smoother scoring-rate estimate), blended in
    if "HxG" in tr.columns:
        trx = tr.dropna(subset=["HxG", "AxG"])
        wtx = 0.5 ** ((trx["Date"].max() - trx["Date"]).dt.days / 730).to_numpy()
        yhx, yax = trx["HxG"].astype(float), trx["AxG"].astype(float)
        preds["poisson"] = 0.6 * preds["poisson"] + 0.4 * poisson_probs(
            trx, te, yhx, yax, rho=rho, alpha=alpha, w=wtx)
        preds_va["poisson"] = 0.6 * preds_va["poisson"] + 0.4 * poisson_probs(
            trx, va, yhx, yax, rho=rho, alpha=alpha, w=wtx)
        print(f"{'poisson+xg':14}{accuracy_score(yte, LABELS_pred(preds['poisson'])):7.3f}"
              f"{_ll(yte, preds['poisson']):10.3f}")
        _score("poisson_xg", yte, preds["poisson"])

    # ------------------------------------------------------------------
    # every other market is a different sum over the SAME scoreline grid -
    # goals-grid + xG-grid blended 0.6/0.4 at the tuned rho/alpha, exactly
    # mirroring the 1X2 blend above (grid_1x2(grid) == preds["poisson"]).
    # ------------------------------------------------------------------
    grid = _fit_grid(tr, te, tr["FTHG"].astype(float), tr["FTAG"].astype(float),
                     rho=rho, alpha=alpha, w=wt)
    if "HxG" in tr.columns:
        grid = 0.6 * grid + 0.4 * _fit_grid(trx, te, yhx, yax, rho=rho, alpha=alpha, w=wtx)
    ou = grid_over_under(grid, line=2.5)
    btts = grid_btts(grid)
    cs = grid_correct_score(grid)

    y_ou = np.where((te["FTHG"] + te["FTAG"]) > 2.5, "over", "under")
    y_btts = np.where((te["FTHG"] > 0) & (te["FTAG"] > 0), "yes", "no")
    print(f"\n{'market':14}{'acc':>7}{'logloss':>10}   n")
    print(f"{'O/U 2.5':14}{(LABELS_ou(ou) == y_ou).mean():7.3f}"
          f"{log_loss(y_ou, ou, labels=['over', 'under']):10.3f}   {len(te)}")
    print(f"{'BTTS':14}{(LABELS_btts(btts) == y_btts).mean():7.3f}"
          f"{log_loss(y_btts, btts[:, ::-1], labels=['no', 'yes']):10.3f}   {len(te)}")

    bou = _book_ou(df)
    if bou is not None:
        t3 = te.copy()
        t3["k"] = (t3["season"] + "|" + t3["Date"].dt.strftime("%Y-%m-%d") + "|"
                   + t3["HomeTeam"].map(normalize_team) + "|" + t3["AwayTeam"].map(normalize_team))
        j = t3.join(bou, on="k").dropna(subset=["p_over", "p_under"])
        y_j = np.where((j["FTHG"] + j["FTAG"]) > 2.5, "over", "under")
        pj = j[["p_over", "p_under"]].to_numpy()
        print(f"{'bookmaker O/U':14}{(LABELS_ou(pj) == y_j).mean():7.3f}"
              f"{log_loss(y_j, pj, labels=['over', 'under']):10.3f}   ({len(j)}/{len(te)})")
    print("(no Bet365 BTTS line in this data - football-data.co.uk doesn't carry one - "
          "BTTS is reported unbenchmarked)")

    # geometric blend of poisson + logreg + hgb, weights tuned on val - hgb
    # was fit and reported above but never actually blended in before, even
    # though its errors are only partly correlated with the other two (the
    # whole reason train_value_model.py's stacks use multiple base learners).
    # 2 free weights (the third is 1 - the other two) -> a grid search over
    # the simplex (0.05 steps) is simple and robust here, no need for a
    # gradient optimizer that could catch a bad local optimum on this surface.
    def _gblend(ps, w):
        z = np.exp(sum(wi * np.log(np.clip(p, 1e-6, 1)) for wi, p in zip(w, ps)))
        return z / z.sum(1, keepdims=True)
    from scipy.optimize import minimize_scalar
    grid = np.arange(0, 1.001, 0.05)
    best_w, best_bll = (1.0, 0.0, 0.0), 9.9
    for w1 in grid:
        for w2 in grid[grid <= 1.0 - w1 + 1e-9]:
            w3 = 1.0 - w1 - w2
            pv = _gblend([preds_va["poisson"], preds_va["logreg"], preds_va["hgb"]], [w1, w2, w3])
            ll = _ll(yva, pv)
            if ll < best_bll:
                best_w, best_bll = (w1, w2, w3), ll
    pf_va = _gblend([preds_va["poisson"], preds_va["logreg"], preds_va["hgb"]], best_w)
    pf = _gblend([preds["poisson"], preds["logreg"], preds["hgb"]], best_w)
    print(f"{'blend(poi=%.2f,lr=%.2f,hgb=%.2f)' % best_w:28}"
          f"{accuracy_score(yte, LABELS_pred(pf)):7.3f}{_ll(yte, pf):10.3f}  (val logloss {best_bll:.3f})")
    _score("pure", yte, pf)

    if args.hybrid and {"mkt_pA", "mkt_pD", "mkt_pH"}.issubset(df.columns):
        mk_va = np.where(np.isnan(va[["mkt_pA", "mkt_pD", "mkt_pH"]].to_numpy()),
                         pf_va, va[["mkt_pA", "mkt_pD", "mkt_pH"]].to_numpy())
        mk_te = np.where(np.isnan(te[["mkt_pA", "mkt_pD", "mkt_pH"]].to_numpy()),
                         pf, te[["mkt_pA", "mkt_pD", "mkt_pH"]].to_numpy())
        b = minimize_scalar(lambda b: _ll(yva, _gblend([mk_va, pf_va], [b, 1 - b])),
                            bounds=(0.3, 1.0), method="bounded").x
        pf = _gblend([mk_te, pf], [b, 1 - b])
        print(f"{'hybrid(b=%.2f)' % b:14}{accuracy_score(yte, LABELS_pred(pf)):7.3f}{_ll(yte, pf):10.3f}")
        _score("hybrid", yte, pf)

    bp = _book(df)
    if bp is not None:
        t2 = te.copy()
        t2["k"] = (t2["season"] + "|" + t2["Date"].dt.strftime("%Y-%m-%d") + "|"
                   + t2["HomeTeam"].map(normalize_team) + "|" + t2["AwayTeam"].map(normalize_team))
        j = t2.join(bp, on="k").dropna(subset=["pA", "pD", "pH"])
        pb = j[["pA", "pD", "pH"]].to_numpy()
        print(f"{'bookmaker':14}{accuracy_score(j['FTR'], LABELS_pred(pb)):7.3f}"
              f"{_ll(j['FTR'], pb):10.3f}   ({len(j)}/{len(te)})")
        _score("bookmaker", j["FTR"], pb)
    model_metrics.update("outcome", {"test_seasons": sorted(te["season"].unique()),
                                     "n_test": int(len(te)), **scores})

    # a second pass, scoring EVERY row (not just the temporal test split) with
    # the same trained-on-`tr`-only models - genuinely out-of-sample for 2023-26
    # (val/test/live), in-sample (optimistic) for <=2022-23 (train) - plus the
    # upcoming fixtures (match_model_upcoming.csv, pre-match features from
    # build_match_model_table.py), split "upcoming": the headline model's
    # pre-match odds, which the site publishes and the forward-test ledger
    # freezes. 1X2 is the full pure blend {poisson, logreg, hgb} at the
    # validation-tuned weights; O/U, BTTS and correct score come from the grid.
    # Written by the plain run only - in --hybrid mode logreg / HGB carry market
    # features that upcoming fixtures don't have yet.
    if not args.hybrid:
        up_path = PROC / "match_model_upcoming.csv"
        up = pd.read_csv(up_path) if up_path.exists() else pd.DataFrame(columns=df.columns)
        if len(up):
            up["Date"] = pd.to_datetime(up["Date"])
            up[["promoted_h", "promoted_a"]] = up[["promoted_h", "promoted_a"]].fillna(0)
        dfa = pd.concat([df, up], ignore_index=True) if len(up) else df.reset_index(drop=True)
        split = np.select(
            [dfa["FTR"].isna(), dfa["season"] <= "2022-23", dfa["season"] == "2023-24",
             dfa["season"].isin(["2024-25", "2025-26"])],
            ["upcoming", "train", "val", "test"], default="live")
        def _grid_p(fit, rows, lr, hg):
            w_ = 0.5 ** ((fit["Date"].max() - fit["Date"]).dt.days.to_numpy() / 730)
            g = _fit_grid(fit, rows, fit["FTHG"].astype(float), fit["FTAG"].astype(float),
                          rho=rho, alpha=alpha, w=w_)
            if "HxG" in fit.columns:
                fx = fit.dropna(subset=["HxG", "AxG"])
                wx = 0.5 ** ((fx["Date"].max() - fx["Date"]).dt.days.to_numpy() / 730)
                g = 0.6 * g + 0.4 * _fit_grid(fx, rows, fx["HxG"].astype(float), fx["AxG"].astype(float),
                                              rho=rho, alpha=alpha, w=wx)
            return g, _gblend([grid_1x2(g), _order(lr, lr.predict_proba(rows[FEATURES])),
                               _order(hg, hg.predict_proba(rows[FEATURES]))], best_w)

        grid_all, p1x2_all = _grid_p(tr, dfa, logreg, hgb)
        # live + upcoming rows: the same tuned models refit on every COMPLETED
        # season, so the published odds learn from 2023-26 too. The current
        # season stays out of the fit, so its live rows remain out-of-sample.
        fwd = np.isin(split, ["live", "upcoming"])
        if fwd.any():
            from sklearn.base import clone
            full = df[df["season"] <= "2025-26"]
            lr_f = clone(logreg).fit(full[FEATURES], full["FTR"])
            hg_f = clone(hgb).fit(full[FEATURES], full["FTR"])
            g_f, p_f = _grid_p(full, dfa[fwd], lr_f, hg_f)
            grid_all[..., fwd], p1x2_all[fwd] = g_f, p_f
        all_out = dfa[["season", "comp", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]].copy()
        all_out["split"] = split
        all_out[["p_away", "p_draw", "p_home"]] = np.round(p1x2_all, 4)
        ou_all, btts_all, cs_all = grid_over_under(grid_all), grid_btts(grid_all), grid_correct_score(grid_all)
        all_out["p_over25"] = np.round(ou_all[:, 0], 4)
        all_out["p_under25"] = np.round(ou_all[:, 1], 4)
        all_out["p_btts_yes"] = np.round(btts_all[:, 0], 4)
        all_out["p_btts_no"] = np.round(btts_all[:, 1], 4)
        for score, p in cs_all.items():
            all_out[f"p_cs_{score.replace('-', '_')}"] = np.round(p, 4)
        all_out.to_csv(PROC / "outcome_model_predictions_all.csv", index=False)
        print(f"wrote {PROC / 'outcome_model_predictions_all.csv'}  ({len(all_out)} rows, "
              f"{(split == 'live').sum()} live 2026-27, {(split == 'upcoming').sum()} upcoming)")

    # pure output = the {poisson, logreg, hgb} blend (now genuinely better
    # than poisson+xg alone on its own - see the printed table above);
    # hybrid = that same blend further blended with the market's opening
    # odds. O/U, BTTS and correct score aren't touched by --hybrid - there's
    # no market opening line for them to blend against, only the Bet365 O/U
    # closing line to benchmark against below.
    final = pf
    out = te[["season", "comp", "Date", "HomeTeam", "AwayTeam", "FTR"]].copy()
    out[["p_away", "p_draw", "p_home"]] = np.round(final, 4)
    out["p_over25"] = np.round(ou[:, 0], 4)
    out["p_under25"] = np.round(ou[:, 1], 4)
    out["p_btts_yes"] = np.round(btts[:, 0], 4)
    out["p_btts_no"] = np.round(btts[:, 1], 4)
    for score, p in cs.items():
        out[f"p_cs_{score.replace('-', '_')}"] = np.round(p, 4)
    name = "outcome_model_predictions_hybrid.csv" if args.hybrid else "outcome_model_predictions.csv"
    out.to_csv(PROC / name, index=False)
    print(f"\nwrote {PROC / name}")


def LABELS_pred(p):
    return np.array(LABELS)[p.argmax(1)]


def LABELS_ou(p):
    return np.array(["over", "under"])[np.asarray(p).argmax(1)]


def LABELS_btts(p):
    return np.array(["yes", "no"])[np.asarray(p).argmax(1)]


if __name__ == "__main__":
    main()
