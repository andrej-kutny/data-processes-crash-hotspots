"""Evaluation of the chosen model against today's list (WP1 baseline), every year, with its uncertainty. Run after tune.py.

Protocol, fixed before looking at 2025 and 2026:
  - Model: data/processed/model.json (chosen by tune.py on the crashes of 2023 and 2024 only).
  - Rolling origin: each year is ranked by a model trained on earlier feature years only.
  - KPI (WP1): share of all KSI crashes of the year that fall in the 100 top-ranked zones.
  - Difference = observed difference in KSI crashes caught. Its 90% range comes from 1,000 resamples of the zones with
    both lists fixed (re-ranking inside each resample does not centre on the observed difference; the WP3 deck did that
    and reported the median of the resamples, -0.2 pts, instead of the observed -1.1 pts).
  - Business translation for the WP1 test year (2025): hits, false alarms, misses, value at stake.
Writes data/processed/results.json for the memo.

    python src/evaluate.py
"""
import json

import numpy as np

from common import DATA, REPORT, TOP, TOTAL, TUNE, YEARS, chosen, crashes, fit_predict, label, rows, t, y

N_BOOT = 1000
WP1_BASELINE, WP1_CEILING = 0.187, 0.353  # published in WP1: 2024 list vs 2025 crashes
VALUE = {"serious injury": 355_000, "death": 2_000_000}  # EUR per victim, as used in WP3 (DGT 2024)
PREVENTED = [0.05, 0.10, 0.20]  # share of covered KSI crashes that patrols might prevent: scenarios, not estimates


def top(score, k=TOP):
    return np.argsort(-score, kind="stable")[:k]


def compare(pred, yr, rng):
    r = rows(yr)
    s_m, s_b, yy = pred[r], t.crashes_1y.values[r].astype(float), y[r]
    outside = TOTAL[yr + 1] - yy.sum()  # KSI crashes in zones with no crash in the past 3 years
    m, b = int(yy[top(s_m)].sum()), int(yy[top(s_b)].sum())
    w = np.zeros(len(yy))
    w[top(s_m)] += 1
    w[top(s_b)] -= 1  # +1 only on the model's list, -1 only on today's, 0 on both or neither
    # lists fixed (they are made from past data); resample which zones got the crashes
    mult = rng.multinomial(len(yy), np.full(len(yy), 1 / len(yy)), size=N_BOOT)
    d = 100 * (mult @ (yy * w)) / (mult @ yy + outside)
    return {"year": label(yr), "used_for_choice": yr in TUNE, "ksi_total": int(TOTAL[yr + 1]),
            "today_caught": b, "model_caught": m, "today_share": b / TOTAL[yr + 1], "model_share": m / TOTAL[yr + 1],
            "diff_crashes": m - b, "diff_pts": 100 * (m - b) / TOTAL[yr + 1],
            "diff_90_lo": float(np.percentile(d, 5)), "diff_90_hi": float(np.percentile(d, 95)),
            "p_model_ahead": float(np.mean(d > 0)), "p_tie": float(np.mean(d == 0)), "boot": d}


if __name__ == "__main__":
    model, cols, spec = chosen()
    P = fit_predict(model, cols)
    rng = np.random.default_rng(0)
    res = [compare(P[yr], yr, rng) for yr in YEARS]

    print(f"Chosen model: {spec['family']} {spec['params']}, {len(cols)} columns ({', '.join(spec['groups'])})\n")
    print("YEAR BY YEAR: top-100 zones, share of the year's KSI crashes (each year predicted from earlier years only)")
    for r in res:
        tag = "tuning year" if r["used_for_choice"] else "never used to choose"
        print(f"  {r['year']:12s} today {r['today_share']:.1%}  model {r['model_share']:.1%}  difference {r['diff_crashes']:+d} crashes "
              f"= {r['diff_pts']:+.1f} pts (90% range {r['diff_90_lo']:+.1f} to {r['diff_90_hi']:+.1f}); "
              f"model ahead in {r['p_model_ahead']:.0%} of resamples, tied {r['p_tie']:.0%}   [{tag}]")
    held = [r for r in res if not r["used_for_choice"]]
    for name, group in [("all four years", res), ("held-out years (2025, 2026)", held)]:
        tot = sum(r["ksi_total"] for r in group)
        diff = sum(r["diff_crashes"] for r in group)
        pooled = sum(r["boot"] * r["ksi_total"] for r in group) / tot  # resamples combined, weighted by year size
        print(f"  POOLED, {name}: {diff:+d} crashes of {tot} = {100 * diff / tot:+.2f} pts "
              f"(90% range {np.percentile(pooled, 5):+.1f} to {np.percentile(pooled, 95):+.1f}); model ahead in {np.mean(pooled > 0):.0%}")

    # WP1 test year in detail
    yr = 2024
    r = rows(yr)
    yy, s_m, s_b = y[r], P[yr][r], t.crashes_1y.values[r].astype(float)
    tm, tb = top(s_m), top(s_b)
    k25 = crashes[(crashes.year == yr + 1) & crashes.ksi]
    fatal_share = k25.fatal.mean()
    value_per_crash = fatal_share * VALUE["death"] + (1 - fatal_share) * VALUE["serious injury"]
    ceiling = np.sort(yy)[::-1][:TOP].sum()
    test = {
        "today_share": int(yy[tb].sum()) / TOTAL[yr + 1], "model_share": int(yy[tm].sum()) / TOTAL[yr + 1],
        "today_matches_wp1": abs(int(yy[tb].sum()) / TOTAL[yr + 1] - WP1_BASELINE) < 0.005,
        "hindsight_ceiling": ceiling / TOTAL[yr + 1],
        "zones_hit_model": int((yy[tm] > 0).sum()), "zones_hit_today": int((yy[tb] > 0).sum()),
        "missed_model": int(TOTAL[yr + 1] - yy[tm].sum()), "missed_today": int(TOTAL[yr + 1] - yy[tb].sum()),
        "zones_in_both": len(set(tm) & set(tb)),
        "expected_in_top_model": float(s_m[tm].sum()), "actual_in_top_model": int(yy[tm].sum()),
        "fatal_share_of_ksi": float(fatal_share), "value_per_ksi_crash": float(value_per_crash),
        "gap_to_ceiling": int(ceiling - yy[tb].sum()),
    }
    print(f"\nTEST YEAR 2025 (WP1 baseline year): {TOTAL[yr + 1]} KSI crashes")
    print(f"  Today's list {test['today_share']:.1%} [WP1 published {WP1_BASELINE:.1%}: {'matches' if test['today_matches_wp1'] else 'DIFFERS'}]"
          f" | model {test['model_share']:.1%} | hindsight ceiling {test['hindsight_ceiling']:.1%} [WP1 {WP1_CEILING:.1%}]")
    print(f"  Flagged zones with a KSI crash: model {test['zones_hit_model']}/100, today {test['zones_hit_today']}/100"
          f" -> false alarms {100 - test['zones_hit_model']} vs {100 - test['zones_hit_today']}")
    print(f"  KSI crashes outside the list (misses): model {test['missed_model']}, today {test['missed_today']}; zones in both lists: {test['zones_in_both']}")
    print(f"  Calibration in the model's top 100: expected {test['expected_in_top_model']:.0f} KSI crashes, actual {test['actual_in_top_model']}")

    # How much of the hindsight ceiling is reachable at all? Rank by every year's KSI crashes, the predicted year included.
    k = crashes[crashes.ksi & (crashes.year != 2020)].groupby(["zx", "zy", "year"]).size().unstack(fill_value=0)
    with_target = k.loc[k.sum(axis=1).nlargest(TOP).index, yr + 1].sum() / TOTAL[yr + 1]
    print(f"  Even ranking by all KSI crashes 2019-2026 (2025 itself included) catches only {with_target:.1%} of 2025:"
          f" the {WP1_CEILING:.1%} ceiling is mostly chance, not a reachable target")
    test["ranking_with_2025_included"] = float(with_target)

    test["realistic_gap"] = int(round(with_target * TOTAL[yr + 1] - yy[tb].sum()))
    print(f"\nVALUE (scenarios): {fatal_share:.0%} of 2025 KSI crashes were fatal -> ~EUR {value_per_crash / 1e3:.0f}k per KSI crash")
    gain = sum(r["diff_crashes"] for r in res) / len(res)
    for name, n in [("model gain, mean of 4 years", gain), (f"realistic best list ({with_target:.1%})", test["realistic_gap"]),
                    (f"hindsight list ({test['hindsight_ceiling']:.1%}, unreachable)", test["gap_to_ceiling"])]:
        print(f"  {name:42s} {n:+5.1f} KSI crashes covered/yr -> " + ", ".join(
            f"EUR {n * p * value_per_crash / 1e3:,.0f}k if {p:.0%} prevented" for p in PREVENTED))

    out = {"model": spec, "years": [{k_: v for k_, v in r.items() if k_ != "boot"} for r in res], "test_2025": test,
           "mean_gain_crashes_per_year": gain}
    (DATA / "processed" / "results.json").write_text(json.dumps(out, indent=1, default=float))
    print("\n-> data/processed/results.json")
