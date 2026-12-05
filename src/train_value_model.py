"""Step 7 - value regression: predict a player's market value from his season.

Target = log1p(market_value_eur) (Transfermarkt / Sofascore, see step 3).
Features = age, position, minutes, and per-90 productivity (goals, assists, shots,
xG, xA, xG-chain, fouls, cards, aerials) - the columns available for every season
(the advanced passing/defense block only exists 2020-22, so it's left out for a
model that generalises across seasons).

Temporal split: train 2020-21..2023-24, test 2024-25 + 2025-26. Goalkeepers are
excluded (value driven by different factors - a separate model later).

Run:  py -3.11 src/train_value_model.py

Output:
    data/processed/value_model_predictions.csv   test-set actual vs predicted
    models/value_model.pkl                       fitted pipeline
    (stdout) metrics + top coefficients
"""

from __future__ import annotations

import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_metrics  # noqa: E402
from live.schema import deaccent, normalize_team  # noqa: E402
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "processed" / "fbref_player_season_stats.csv"
PRED = ROOT / "data" / "processed" / "value_model_predictions.csv"
AGING_CURVE = ROOT / "data" / "processed" / "aging_curve.csv"
MODEL = ROOT / "models" / "value_model.pkl"

TRAIN_SEASONS = ["2020-21", "2021-22", "2022-23", "2023-24"]
TEST_SEASONS = ["2024-25", "2025-26"]

CAP_EUR = 220_000_000    # Transfermarkt's effective ceiling - predictions clip here
BLEND_W = 0.5            # weight on the change-from-last-value view vs. the direct one

# raw column -> feature name (per-90 unless noted). We divide the totals by 90s.
PER90 = {
    "standard__Performance_Gls": "goals_p90",
    "standard__Performance_Ast": "assists_p90",
    "standard__Performance_G-PK": "npg_p90",
    "standard__Performance_CrdY": "yellow_p90",
    "shooting__Standard_Sh": "shots_p90",
    "shooting__Standard_SoT": "sot_p90",
    "understat__xg": "xg_p90",
    "understat__np_xg": "npxg_p90",
    "understat__xa": "xa_p90",
    "understat__key_passes": "kp_p90",
    "understat__xg_chain": "xgchain_p90",
    "understat__xg_buildup": "xgbuildup_p90",
    "misc__Performance_Fls": "fouls_p90",
    "misc__Performance_Fld": "fouled_p90",
    # defensive / build-up volume - available every season from FBref's basic
    # 'misc' table (the gated advanced tables aren't), fresh for the current
    # season from FotMob. Lets the model separate a ball-winning midfielder or
    # an overlapping full-back from a same-output player who does neither.
    "misc__Performance_Int": "int_p90",
    "misc__Performance_TklW": "tklw_p90",
    "misc__Performance_Crs": "crosses_p90",
    "misc__Performance_Off": "offsides_p90",
}
FLAT = {
    "standard__Playing Time_Min": "minutes",
    "standard__Playing Time_Starts": "starts",
    "shooting__Standard_G/Sh": "g_per_shot",
    "shooting__Standard_SoT%": "sot_pct",
    "playing_time__Starts_Compl": "complete_matches",
    "playing_time__Playing Time_Mn/MP": "mins_per_match",
    "standard__Performance_PKatt": "pens_taken",          # designated taker -> status
    # how the team does with this player on the pitch - a strong, low-circularity
    # value signal (good players lift results; also captures being trusted in
    # the big games) that the model wasn't using.
    "playing_time__Team Success_PPM": "team_ppm_on",
    "playing_time__Team Success_+/-90": "team_gd90_on",
    "playing_time__Team Success_On-Off": "team_on_off",
}


def _norm_team(s):
    s = str(s).lower()
    return re.sub(r"[^a-z0-9 ]", " ", s).strip()


def _key(s) -> str:
    """Player key matching value_history.csv / _norm_name(player_slug)."""
    if not isinstance(s, str):
        return ""
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", deaccent(s).lower().replace("'", "")).split())


def _pos_group(p: str) -> str:
    p = str(p).split(",")[0]
    return {"GK": "GK", "DF": "DF", "MF": "MF", "FW": "FW"}.get(p, "MF")


_SEASON_ORDER = {f"{y}-{str(y + 1)[-2:]}": y - 2013 for y in range(2013, 2028)}


def build_xy(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["n90"] = pd.to_numeric(d["standard__Playing Time_90s"], errors="coerce")
    d["age"] = pd.to_numeric(d["Age"], errors="coerce")
    # FBref leaves Age blank early in a season - fall back to (start year - birth year)
    _by = pd.to_numeric(d["Born"], errors="coerce")
    d["age"] = d["age"].fillna(d["season"].str[:4].astype(float) - _by)
    d["pos"] = d["Pos"].map(_pos_group)
    d["mv"] = pd.to_numeric(d["market_value_eur"], errors="coerce")

    # prior-season value (value is strongly autocorrelated - the biggest lever).
    # value_history.csv unions the big-5 mirror (2015-22, so 2020-21 rows and
    # cross-league movers get a lag) + scrape + Sofascore + every fuzzy fill.
    d["_pk"] = d["player_slug"].map(_key)
    d["_ord"] = d["season"].map(_SEASON_ORDER)
    d["_min"] = pd.to_numeric(d["standard__Playing Time_Min"], errors="coerce")

    vh_path = SRC.parent / "value_history.csv"
    if vh_path.exists():
        vh = pd.read_csv(vh_path)
        vh["_pk"] = vh["player_key"].map(_key)
        vh["_ord"] = vh["season"].map(_SEASON_ORDER)
        vh = vh.dropna(subset=["_ord"]).groupby(["_pk", "_ord"], as_index=False)[
            "market_value_eur"].max().rename(columns={"market_value_eur": "mv"})
    else:
        vh = d[["_pk", "_ord", "mv"]].dropna().drop_duplicates()

    for lag in (1, 2):
        p = vh.rename(columns={"mv": f"prev{lag}_mv"}).copy()
        p["_ord"] = p["_ord"] + lag
        d = d.merge(p, on=["_pk", "_ord"], how="left")

    # as-of join: the most recent value known *strictly before* the target
    # season, plus how many seasons stale it is (a debutant gets prev_any = NaN)
    tgt = d[["_pk", "_ord"]].drop_duplicates()
    aj = tgt.merge(vh.rename(columns={"_ord": "_vord", "mv": "prev_any_mv"}),
                   on="_pk", how="left")
    aj = aj[aj["_vord"] < aj["_ord"]].sort_values("_vord")
    aj = aj.groupby(["_pk", "_ord"], as_index=False).last()
    aj["prev_staleness"] = aj["_ord"] - aj["_vord"]
    d = d.merge(aj[["_pk", "_ord", "prev_any_mv", "prev_staleness"]],
                on=["_pk", "_ord"], how="left")

    # prev-season minutes for the minutes-trend feature (our data only)
    mn = d.dropna(subset=["_min"]).groupby(["_pk", "_ord"], as_index=False)["_min"].max()
    mn["_ord"] = mn["_ord"] + 1
    d = d.merge(mn.rename(columns={"_min": "prev1_min"}), on=["_pk", "_ord"], how="left")

    # contract years remaining at the season's midpoint (Jan 1 of the end year)
    d["_ce"] = pd.to_datetime(d.get("contract_expiry"), errors="coerce")
    d["_ref"] = pd.to_datetime(d["season"].str[:4].astype(float).add(1).astype("Int64").astype(str)
                               + "-01-01", errors="coerce")
    d["contract_years"] = ((d["_ce"] - d["_ref"]).dt.days / 365).clip(-1, 6)

    # club strength + how central the player is to the squad's attack
    sq_path = SRC.parent / "squad_season_features.csv"
    if sq_path.exists():
        sq = pd.read_csv(sq_path).rename(columns={"team": "Squad"})
        d = d.merge(sq[["season", "src_league", "Squad", "squad_xg", "squad_xa",
                        "mean_age_wtd"]],
                    on=["season", "src_league", "Squad"], how="left")
        # PREVIOUS season's squad value / core-18 value - club spending power,
        # non-circular (this season's squad value is built from this season's
        # player values, which would leak the target).
        sq["_ord"] = sq["season"].map(_SEASON_ORDER) + 1
        d = d.merge(sq[["_ord", "src_league", "Squad", "squad_value_eur",
                        "core18_value_eur"]].rename(
            columns={"squad_value_eur": "prev_squad_value",
                     "core18_value_eur": "prev_core18_value"}),
            on=["_ord", "src_league", "Squad"], how="left")
    else:
        d["prev_squad_value"] = d["squad_xg"] = d["squad_xa"] = np.nan
        d["mean_age_wtd"] = d["prev_core18_value"] = np.nan

    # three reasons a row can lack a usable prior value - surfaced as features
    # (not just used for the site's baseline-value imputation) since they matter
    # beyond the cold-start segment: is_promoted flags a club new to its league
    # this season (build_current_season_stats.py's PROMO_FACTOR division
    # adjustment uses the same test); is_academy_age proxies a first-team debut
    # too early for scouting-driven output stats to have caught up with
    # reputation; is_brand_new means this dataset has never seen the player
    # before at all (vs. a cross-league mover we've tracked without a value).
    _team_key = d["Squad"].map(normalize_team)
    _seen_pairs = set(zip(d["src_league"], _team_key, d["_ord"]))
    d["is_promoted"] = [
        (lg, tk, o - 1) not in _seen_pairs
        for lg, tk, o in zip(d["src_league"], _team_key, d["_ord"])
    ]
    d["is_academy_age"] = d["age"] <= 20
    d["is_brand_new"] = d["_ord"] == d.groupby("_pk")["_ord"].transform("min")

    # last transfer fee (targeted TM profile backfill - pull_transfermarkt_scrape.py
    # --profiles): a fee negotiated for the move to the player's current club is a
    # strong value proxy even with zero minutes played, cheapest to get right where
    # has_any_prev == 0 has no better anchor.
    fee_path = SRC.parent / "tm_transfer_fees.csv"
    if fee_path.exists():
        fee = pd.read_csv(fee_path)
        fee["_pk"] = fee["player_name"].map(_key)
        d = d.merge(fee[["_pk", "season", "fee_eur", "fee_is_loan", "fee_is_free"]],
                    on=["_pk", "season"], how="left")
    else:
        d["fee_eur"] = d["fee_is_loan"] = d["fee_is_free"] = np.nan

    d["imputed"] = pd.to_numeric(d.get("market_value_imputed"), errors="coerce").fillna(0)
    # keep anyone with a value or any minutes (the n90 >= 8 cut for fit/eval is
    # applied in main; current-season rows have few minutes but still need a
    # predicted value for the site)
    d = d[((d["mv"].notna()) | (d["_min"].fillna(0) > 0)) & d["age"].notna()]
    d["_xg"] = pd.to_numeric(d.get("understat__xg"), errors="coerce")

    # the workhorse: log of the last known value. prev1 (season-1) if we have it,
    # else the as-of value carried forward, with staleness so the model can
    # discount it. Only ~5% of rows (true debutants) end up with neither.
    p1 = np.log1p(d["prev1_mv"])
    pany = np.log1p(d["prev_any_mv"])
    prev_best = p1.fillna(pany)
    stale = d["prev_staleness"].where(p1.isna(), 1).fillna(0)
    out = pd.DataFrame({
        "season": d["season"], "src_league": d["src_league"],
        "Player": d["Player"], "Squad": d["Squad"],
        "age": d["age"], "age_sq": d["age"] ** 2,
        "peak_dist": (d["age"] - 26).abs(),
        "pos": d["pos"],
        "prev_log_value": prev_best,
        "prev1_log_value": p1,
        "prev2_log_value": np.log1p(d["prev2_mv"]),
        "prev_staleness": stale,
        "value_momentum": (p1.fillna(pany) - np.log1p(d["prev2_mv"])),
        "prev_x_youth": prev_best * (25 - d["age"]).clip(-8, 8),
        "prev_x_age": prev_best * (d["age"] - 26),
        "has_prev": d["prev1_mv"].notna().astype(int),
        "has_any_prev": d["prev_any_mv"].notna().astype(int),
        "is_promoted": d["is_promoted"].astype(int),
        "is_academy_age": d["is_academy_age"].astype(int),
        "is_brand_new": d["is_brand_new"].astype(int),
        "last_transfer_fee_log": np.log1p(pd.to_numeric(d["fee_eur"], errors="coerce")),
        "fee_is_loan": pd.to_numeric(d["fee_is_loan"], errors="coerce").fillna(0),
        "fee_is_free": pd.to_numeric(d["fee_is_free"], errors="coerce").fillna(0),
        "contract_years": d["contract_years"],
        "minutes_trend": np.log1p(d["_min"]) - np.log1p(d["prev1_min"]),
        "club_log_value": np.log1p(d["prev_squad_value"]),
        "club_core18_log_value": np.log1p(d["prev_core18_value"]),
        "club_x_youth": np.log1p(d["prev_squad_value"]) * (25 - d["age"]).clip(-8, 8),
        "squad_age": pd.to_numeric(d["mean_age_wtd"], errors="coerce"),
        "xg_share": d["_xg"] / (pd.to_numeric(d["squad_xg"], errors="coerce") + 1),
        "xa_share": pd.to_numeric(d.get("understat__xa"), errors="coerce")
        / (pd.to_numeric(d["squad_xa"], errors="coerce") + 1),
        "nation": d["Nation"].astype(str).str.split().str[-1],
        "y": np.log1p(d["mv"]),
        "market_value_eur": d["mv"],
        "imputed": d["imputed"].astype(int),
        "n90": d["n90"],
    })
    for col, name in PER90.items():
        out[name] = pd.to_numeric(d.get(col), errors="coerce") / d["n90"]
    for col, name in FLAT.items():
        out[name] = pd.to_numeric(d.get(col), errors="coerce")
    return out.reset_index(drop=True)


def main(train_seasons=TRAIN_SEASONS, evaluate=True):
    df = build_xy(pd.read_csv(SRC, low_memory=False))

    # nationality premium: encode each nation as the mean log-value of its
    # players in the TRAIN years only (no leakage), shrunk toward the global
    # mean for small samples. Brazil/France/England command a premium; a
    # 20-cap nation with 3 players in the data shouldn't swing a prediction.
    _tr_mask = df["season"].isin(train_seasons) & (df["imputed"] == 0) & df["y"].notna()
    _g = df.loc[_tr_mask].groupby("nation")["y"]
    _mu, _n = _g.mean(), _g.count()
    _glob = df.loc[_tr_mask, "y"].mean()
    _enc = ((_n * _mu + 12 * _glob) / (_n + 12)).to_dict()
    df["nation_premium"] = df["nation"].map(_enc).fillna(_glob)
    df = df.drop(columns=["nation"])

    feat_num_all = [c for c in df.columns
                    if c not in ("season", "src_league", "Player", "Squad", "pos", "y",
                                 "market_value_eur", "imputed", "n90")]
    feat_cat = ["pos", "src_league"]

    # fit + evaluate only on rows with a *real* value and a real sample of the
    # season (>= 8 full 90s); never on the parser's peer-median imputations.
    # Predictions are still written for every row, current season included.
    fit_ok = (df["imputed"] == 0) & (df["y"].notna()) & (df["n90"] >= 8)
    tr = df[fit_ok & df["season"].isin(train_seasons)]
    te = df[fit_ok & df["season"].isin(TEST_SEASONS)]
    is_cold_tr = (tr["has_any_prev"] == 0).to_numpy()
    tr_warm, tr_cold = tr[~is_cold_tr], tr[is_cold_tr]

    # cold-start rows (has_any_prev == 0, ~10% of fit rows) have never had a
    # market value recorded, so prev_log_value is anchored on the global median
    # rather than anything specific to the player - a residual-from-anchor view
    # is meaningless for them, and the anchor-derived features just add noise.
    # They're a different regime (debutants, promotions, cross-league movers)
    # and get their own direct-only stack, trained on its own feature set.
    COLD_DROP = {"prev_log_value", "prev1_log_value", "prev2_log_value",
                 "value_momentum", "prev_x_youth", "prev_x_age", "prev_staleness"}

    # coverage filters are computed PER SEGMENT, not over the combined tr: a
    # targeted-backfill feature (e.g. last_transfer_fee_log) will never reach
    # 50% coverage across the whole training set, only within the cold rows
    # it's scraped for - filtering against the mixed population would silently
    # drop it the moment it's added, before it ever gets a chance to help.
    feat_num = [c for c in feat_num_all
                if pd.to_numeric(tr_warm[c], errors="coerce").notna().mean() > 0.5]
    feat_num_cold = [c for c in feat_num_all if c not in COLD_DROP
                     and pd.to_numeric(tr_cold[c], errors="coerce").notna().mean() > 0.5]
    print(f"train {len(tr)} (seasons {train_seasons})  |  test {len(te)} ({TEST_SEASONS})"
          f"  |  GK in train: {(tr['pos'] == 'GK').sum()}")
    print(f"features: {len(feat_num)} warm numeric, {len(feat_num_cold)} cold numeric, "
          f"+ {feat_cat}")

    def _make_bases(fnum):
        ridge_pre = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("sc", StandardScaler())]), fnum),
            ("cat", OneHotEncoder(handle_unknown="ignore"), feat_cat),
        ])
        ohe_pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), feat_cat),
        ], remainder="passthrough")
        # base learners - two boosted-tree fits at different depth/shrinkage, a
        # bagged tree, and a linear model. Their errors are only partly correlated
        # so a stack of them beats any one.
        return {
            "hgb_shallow": Pipeline([("pre", ohe_pre), ("m", HistGradientBoostingRegressor(
                random_state=0, max_depth=3, learning_rate=0.03, max_iter=700,
                l2_regularization=2.0, min_samples_leaf=25, max_leaf_nodes=31))]),
            "hgb_deep": Pipeline([("pre", ohe_pre), ("m", HistGradientBoostingRegressor(
                random_state=0, learning_rate=0.02, max_iter=1500, l2_regularization=1.0,
                min_samples_leaf=15, max_leaf_nodes=63, early_stopping=True,
                validation_fraction=0.15, n_iter_no_change=40))]),
            "extratrees": Pipeline([("pre", ohe_pre), ("m", ExtraTreesRegressor(
                n_estimators=600, min_samples_leaf=3, n_jobs=-1, random_state=0))]),
            "ridge": Pipeline([("pre", ridge_pre),
                               ("m", RidgeCV(alphas=np.logspace(-2, 3, 30)))]),
        }
    bases_warm = _make_bases(feat_num)
    bases_cold = _make_bases(feat_num_cold)

    def _prep(frame, fnum):
        X = frame[fnum + feat_cat].copy()
        for c in fnum:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        # low-minute current-season rows can blow a per-90 rate up to inf
        X[fnum] = X[fnum].replace([np.inf, -np.inf], np.nan)
        return X

    Xtr_warm, Xtr_cold = _prep(tr_warm, feat_num), _prep(tr_cold, feat_num_cold)
    cv = KFold(n_splits=5, shuffle=True, random_state=0)

    ytr_warm, ytr_cold = tr_warm["y"].to_numpy(), tr_cold["y"].to_numpy()
    print(f"cold-start split: {len(tr_warm)} warm / {len(tr_cold)} cold "
          f"({len(tr_cold) / len(tr):.0%}) of fit rows")
    # Transfermarkt caps its listings near this; the best players sit just under
    # it. Predictions are squeezed into (~0, CAP] so no one is valued above it
    # and the elite gravitate toward it.
    CAP_LOG = float(np.log1p(CAP_EUR))
    anchor_fill = float(np.nanmedian(tr["prev_log_value"].to_numpy()))

    def _anchor(frame):
        return frame["prev_log_value"].fillna(anchor_fill).to_numpy()

    def _train_stack(X, target, bases):
        """Fit the base learners + a ridge meta-model on `target`. Returns the
        fitted {name: pipe} dict + meta model, and the OOF meta prediction."""
        bs = {n: clone(p) for n, p in bases.items()}
        oof_ = {}
        for n, p in bs.items():
            oof_[n] = cross_val_predict(p, X, target, cv=cv, n_jobs=-1)
            p.fit(X, target)
        cols = list(bs)
        mt = RidgeCV(alphas=np.logspace(-3, 2, 20)).fit(
            np.column_stack([oof_[n] for n in cols]), target)
        return {"bases": bs, "meta": mt, "cols": cols}, \
            mt.predict(np.column_stack([oof_[n] for n in cols]))

    def _stack_pred(st, Xf):
        return st["meta"].predict(
            np.column_stack([st["bases"][n].predict(Xf) for n in st["cols"]]))

    # warm rows: two views of the target - predict log-value directly, and
    # predict the *change* from the last known value (small, bounded - keeps
    # mid-range tight and lets a superstar's prediction climb back toward his
    # prior value). has_any_prev==1 guarantees prev_log_value is never NaN here,
    # so the anchor is always a real prior value, never the global median.
    direct_st, direct_oof = _train_stack(Xtr_warm, ytr_warm, bases_warm)
    anch_tr = _anchor(tr_warm)
    resid_tgt = ytr_warm - anch_tr
    resid_st, resid_oof = _train_stack(Xtr_warm, resid_tgt, bases_warm)

    # cold rows: no anchor to residual against - direct log-value only, on the
    # cold-only feature set (no prior-value-derived columns).
    cold_st, cold_oof = _train_stack(Xtr_cold, ytr_cold, bases_cold)

    # de-shrink the DIRECT view against y; de-shrink only the residual *delta*
    # (the anchor passes through at slope 1, so a EUR200M prior stays near EUR200M).
    da1, da0 = np.polyfit(direct_oof, ytr_warm, 1)
    ra1, ra0 = np.polyfit(resid_oof, resid_tgt, 1)
    ca1, ca0 = np.polyfit(cold_oof, ytr_cold, 1)

    # age curve for carrying a value forward, fit per position by
    # build_aging_curves.py from this model's own real-valued output history
    # (0 at each position's own fitted peak age - see that script). Falls
    # back to the old hand-tuned guess (flat 22-29, -6%/yr after 30, +4%/yr
    # under 21, same for every position) on a fresh clone, before
    # build_aging_curves.py has run once to produce aging_curve.csv.
    if AGING_CURVE.exists():
        _ac = pd.read_csv(AGING_CURVE)
        _age_curve = {pos: dict(zip(g["age"], g["log_adj"])) for pos, g in _ac.groupby("pos")}
    else:
        _age_curve = None

    def _age_level(pos, a_int):
        if _age_curve is None:
            return np.where(a_int >= 30, -0.06 * (a_int - 30), np.where(a_int <= 21, 0.04 * (21 - a_int), 0.0))
        fallback = _age_curve.get("MF", {})
        return np.array([_age_curve.get(p, fallback).get(ai, 0.0) for p, ai in zip(pos, a_int)])

    def _age_adj(frame):
        """ONE year of aging - curve(age) - curve(age - 1) - to add to last
        season's value. (The curve itself is a level, 0 at the peak; adding the
        level instead, as this used to, carried a 33-year-old forward at about
        half his value and a teenager below his. On the 5k+ thin-minutes
        players this path prices, against their real listed values: R2(log)
        0.53 -> 0.69, medAPE 37% -> 28%.)"""
        a = pd.to_numeric(frame["age"], errors="coerce").fillna(26).to_numpy()
        a_int = np.clip(np.round(a), 17, 42).astype(int)
        pos = frame["pos"].to_numpy()
        return _age_level(pos, a_int) - _age_level(pos, a_int - 1)

    def _predict_eur(frame):
        Xf_warm, Xf_cold = _prep(frame, feat_num), _prep(frame, feat_num_cold)
        d = da0 + da1 * _stack_pred(direct_st, Xf_warm)
        r = _anchor(frame) + ra0 + ra1 * _stack_pred(resid_st, Xf_warm)
        warm_blend = np.clip(BLEND_W * r + (1 - BLEND_W) * d, None, CAP_LOG)
        cold_direct = np.clip(ca0 + ca1 * _stack_pred(cold_st, Xf_cold), None, CAP_LOG)
        is_cold = (frame["has_any_prev"] == 0).to_numpy()
        blended = np.where(is_cold, cold_direct, warm_blend)
        # too few minutes this season for any form signal - the best estimate is
        # simply last known value, nudged along an age curve.
        n90 = pd.to_numeric(frame["n90"], errors="coerce").fillna(0).to_numpy()
        carried = np.clip(_anchor(frame) + _age_adj(frame), None, CAP_LOG)
        thin = n90 < 8
        log_v = np.where(thin, carried, blended)
        return np.clip(np.expm1(log_v), 1e4, CAP_EUR)

    if not evaluate:
        return _predict_eur, df

    best_pred = _predict_eur(te)
    act = te["market_value_eur"].to_numpy()
    r2 = r2_score(te["y"], np.log1p(best_pred))
    ape = np.abs(best_pred - act) / act
    print(f"\n  blend(w={BLEND_W}, cap EUR{CAP_EUR/1e6:.0f}M)  R2(log)={r2:.3f}  "
          f"MAE=EUR{mean_absolute_error(act, best_pred)/1e6:.1f}M  "
          f"medAPE={np.median(ape):.0%}  within-2x="
          f"{np.mean(np.maximum(best_pred, act) / np.minimum(best_pred, act) <= 2):.0%}")

    # segment diagnostics - error by value band and by group
    segments = {}
    # groups: R2(log) is meaningful (each spans the full value range)
    for key, lbl, m in [("outfield", "outfield", (te["pos"] != "GK").to_numpy()),
                        ("goalkeepers", "goalkeepers", (te["pos"] == "GK").to_numpy()),
                        ("with_prev", "with prev value", (te["has_any_prev"] == 1).to_numpy()),
                        ("cold_start", "cold start", (te["has_any_prev"] == 0).to_numpy())]:
        if m.sum():
            seg_r2 = r2_score(te["y"][m], np.log1p(best_pred[m]))
            print(f"  [{lbl:16}] n={m.sum():4d}  R2(log)={seg_r2:.3f}  medAPE={np.median(ape[m]):.0%}  "
                  f"pred/listed(med)={np.median(best_pred[m] / act[m]):.2f}")
            segments[key] = {"n": int(m.sum()), "r2_log": model_metrics.r(seg_r2),
                             "medape": model_metrics.r(np.median(ape[m])),
                             "pred_over_listed": model_metrics.r(np.median(best_pred[m] / act[m]), 3),
                             "share": model_metrics.r(m.mean(), 3)}
    # value bands: no R2 (a restricted range makes it meaningless - it goes
    # negative), just bias + median error. Two views, because they answer
    # different questions:
    #   by LISTED value - "how far off are we for players listed at EUR100M+?"
    #     Always below 1 for any noisy model: selecting on a high listing picks
    #     the players listed above what their output supports (regression to the
    #     mean), so this alone doesn't show the model "underprices stars".
    #   by PREDICTED value - "when we say EUR100M, what's the listing?" The
    #     calibration check: 1.00 = calibrated.
    for key, lbl, lo, hi in (("mid", "EUR3-40M", 3e6, 40e6), ("high", "EUR40-100M", 40e6, 100e6),
                             ("elite", "EUR100M+", 100e6, np.inf)):
        m = (act >= lo) & (act < hi)
        mp = (best_pred >= lo) & (best_pred < hi)
        if m.sum():
            print(f"  [{key:5} {lbl:10}] by listed n={m.sum():4d} medAPE={np.median(ape[m]):.0%} "
                  f"pred/listed(med)={np.median(best_pred[m] / act[m]):.2f}   |   by predicted n={mp.sum():4d} "
                  f"listed/pred(med)={np.median(act[mp] / best_pred[mp]) if mp.any() else float('nan'):.2f}")
            segments[key] = {"n": int(m.sum()), "medape": model_metrics.r(np.median(ape[m])),
                             "pred_over_listed": model_metrics.r(np.median(best_pred[m] / act[m]), 3),
                             "share": model_metrics.r(m.mean(), 3),
                             "n_by_pred": int(mp.sum()),
                             "listed_over_pred_by_pred": (model_metrics.r(np.median(act[mp] / best_pred[mp]), 3)
                                                          if mp.any() else None)}
    model_metrics.update("value", {
        "test_seasons": list(TEST_SEASONS), "n_test": int(len(te)),
        "r2_log": model_metrics.r(r2),
        "mae_eur": round(float(mean_absolute_error(act, best_pred))),
        "medape": model_metrics.r(np.median(ape)),
        "within_2x": model_metrics.r(np.mean(np.maximum(best_pred, act) / np.minimum(best_pred, act) <= 2)),
        "segments": segments,
    })

    # predictions for EVERY eligible row (all seasons incl. 2026-27, GK included,
    # peer-imputed rows flagged) so the site has a value for every current player.
    allp = df.copy()
    allp["predicted_eur"] = _predict_eur(allp).round(0)
    # the current season is priced by the same model refit on EVERY completed
    # season, so it learns from the test years too; past seasons keep the
    # train-only model above, so their ratios stay out-of-sample.
    cur = (allp["season"] > max(TEST_SEASONS)).to_numpy()
    if cur.any():
        pred_full, df_full = main(TRAIN_SEASONS + TEST_SEASONS, evaluate=False)
        allp.loc[cur, "predicted_eur"] = pred_full(df_full[cur]).round(0)
    # the thin-minutes "carried" path (last value + a year of aging) never
    # appears in the test set (every test row has minutes) but prices ~40% of
    # published predictions - score it against real listed values, all seasons
    # (rule-based, nothing trained on these rows, so no leakage)
    thin = ((pd.to_numeric(allp["n90"], errors="coerce").fillna(0) < 8) & (allp["has_any_prev"] == 1)
            & (allp["imputed"] == 0) & allp["market_value_eur"].notna()).to_numpy()
    if thin.any():
        ta, tp = allp["market_value_eur"].to_numpy()[thin], allp["predicted_eur"].to_numpy()[thin]
        t_ape = np.abs(tp - ta) / ta
        print(f"  [carried (thin min.)] n={thin.sum():4d}  R2(log)={r2_score(np.log1p(ta), np.log1p(tp)):.3f}  "
              f"medAPE={np.median(t_ape):.0%}  pred/listed(med)={np.median(tp / ta):.2f}")
        segments["carried"] = {"n": int(thin.sum()), "r2_log": model_metrics.r(r2_score(np.log1p(ta), np.log1p(tp))),
                               "medape": model_metrics.r(np.median(t_ape)),
                               "pred_over_listed": model_metrics.r(np.median(tp / ta), 3),
                               "share": model_metrics.r(np.mean(pd.to_numeric(allp["n90"], errors="coerce")
                                                                .fillna(0).to_numpy() < 8), 3),
                               "within_2x": model_metrics.r(np.mean(np.maximum(tp, ta) / np.minimum(tp, ta) <= 2))}
        model_metrics.update("value", {"segments": segments})
    out = allp[["season", "src_league", "Player", "Squad", "pos", "age",
                "market_value_eur", "predicted_eur", "imputed"]].rename(
        columns={"imputed": "value_imputed"})
    out["ratio"] = (out["predicted_eur"] / out["market_value_eur"]).round(2)
    out.sort_values(["season", "market_value_eur"], ascending=[True, False]).to_csv(
        PRED, index=False)
    print(f"wrote {PRED}  ({len(out)} rows, seasons {sorted(out['season'].unique())})")

    MODEL.parent.mkdir(exist_ok=True)
    with MODEL.open("wb") as fh:
        pickle.dump({"direct": direct_st, "resid": resid_st, "cold": cold_st,
                     "anchor_fill": anchor_fill, "blend_w": BLEND_W,
                     "cap_eur": CAP_EUR, "cal": (da0, da1, ra0, ra1),
                     "cold_cal": (ca0, ca1),
                     "features": feat_num + feat_cat,
                     "features_cold": feat_num_cold + feat_cat}, fh)
    print(f"wrote {MODEL}")

    print("\nbiggest over/under-valuations by the model (test set):")
    show = te[["season", "Player", "Squad", "market_value_eur"]].copy()
    show["predicted_eur"] = best_pred.round(0)
    show["err_m"] = (show["predicted_eur"] - show["market_value_eur"]) / 1e6
    print(show.nlargest(5, "err_m").to_string())
    print(show.nsmallest(5, "err_m").to_string())


if __name__ == "__main__":
    main()
