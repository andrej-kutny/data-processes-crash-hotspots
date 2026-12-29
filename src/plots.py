"""Figures for the deck and memo -> results/plots/*.png. Run after evaluate.py (reads model.json and results.json).

  Accuracy (baseline = today's list, the 100 zones with most crashes last year, from the crash records):
    kpi_by_year.png        share of next year's KSI crashes in the top 100: model vs today's list, every year
    list_size.png          the same difference at other list sizes (all four years together)
  When:
    time_of_day.png        crashes, KSI crashes and KSI per 100 crashes by two-hour slot
    weekday.png            the same by day of the week
    time_windows_week.png  week heatmap of crashes and KSI crashes, the patrol windows outlined
    time_windows_slots.png all 84 two-hour slots of the week, windows highlighted
    time_windows_check.png share of next year's KSI crashes inside the windows vs their share of the week's hours
    time_windows_curve.png share of next year's KSI crashes caught by the busiest 1 ... 84 slots: what each extra slot adds
  Weather (relative rate = observed / expected for the same hour, weekday and month; 1 = no effect; 2020 left out):
    weather_precipitation.png  dry / rain light / rain heavy / precipitation at <= 0 C (snow, sleet), by the hour
    weather_temperature.png    temperature bands, by the hour
    weather_visibility.png     visibility at Madrid-Barajas (METAR), by the hour
    weather_change.png         temperature change vs the last 7 days; rain after a dry week, by the day
    weather_reported.png       KSI per 100 crashes by the weather the police wrote in the report
Dotted lines: the average. Error bars: 90% range from resampling hours (or days, or crashes).

    python src/plots.py          # for the memo: results/plots/
    python src/plots.py --deck   # for the slides: results/plots/deck/ (deck palette, Calibri-sized text, no title or
                                 # footnote: the slide carries them)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

import fetch  # noqa: E402
from common import DATA, REPORT, TOP, TUNE, caught, chosen, fit_predict, label, t  # noqa: E402
from features import load_crashes  # noqa: E402
from when import DAYS, Q, slot, table, windows  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "plots"
# reference palette (dataviz skill): categorical slots 1-3, neutral gray, text inks, sequential blue ramp
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#c4c4c4", "#191919", "#666666"
RAMP = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
LIGHT, PALE, FS, FONT = "#84b9f3", "#cce3fd", 7, "DejaVu Sans"  # lighter tier, band fill, small text size
DECK = "--deck" in sys.argv
if DECK:  # TEAM-FINAL.pptx palette: navy, red, slate; Carlito has Calibri's metrics
    OUT = OUT / "deck"
    BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#1B2A41", "#D64045", "#5B7A99", "#C9CFD8", "#1B2A41", "#5B7A99"
    LIGHT, PALE, FS, FONT = "#8EA3BB", "#DCE3EB", 10, "Carlito"
    RAMP = matplotlib.colors.LinearSegmentedColormap.from_list("navy", ["#EEF2F6", "#C3CEDB", "#8EA3BB", "#5B7A99", "#1B2A41"])
PQ = f"p{100 * Q:.0f}"  # the window rule as text, e.g. p33
SLOTS = [f"{2 * s:02d}-{2 * s + 2:02d}" for s in range(12)]
rng = np.random.default_rng(0)
sns.set_theme(style="whitegrid", font=FONT, font_scale=1.25 if DECK else 0.9, rc={
    "axes.edgecolor": GRAY, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "grid.color": "#ececec", "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 150})


def save(fig, name, note):
    if DECK:  # the slide holds the title and the source line; panel titles of multi-panel figures stay
        plots_ = [a for a in fig.axes if a.get_label() != "<colorbar>"]
        if len(plots_) == 1:
            plots_[0].set_title("")
        note = ""
    fig.text(0.01, 0.005, note, color=INK2, fontsize=FS, va="bottom")
    fig.tight_layout(rect=(0, 0.035 * (1 + note.count("\n")) if note else 0, 1, 1))
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("  ", name)


def average(ax, y, text="average", label=None, left=False):
    ax.axhline(y, ls=":", lw=1.5, color=INK, zorder=3, label=label)
    if text:
        ax.annotate(text, (0 if left else 1, y), xycoords=("axes fraction", "data"), xytext=(2 if left else -2, 3),
                    textcoords="offset points", ha="left" if left else "right", va="bottom", color=INK2, fontsize=FS, bbox=dict(fc="white", ec="none", pad=1, alpha=0.85))


def bars(ax, x, y, color, title, ylabel, mean=True):
    sns.barplot(x=x, y=y, color=color, ax=ax, errorbar=None, width=0.8)
    ax.set(title=title, xlabel="", ylabel=ylabel)
    if mean:
        average(ax, np.mean(y), left=len(x) > 7)  # by hour the night bars on the left are low: room for the label


# ---------------------------------------------------------------- data
c = load_crashes()
c["date"] = pd.to_datetime(c.fecha, format="%d/%m/%Y")
c["hour"] = c.hora.str.split(":").str[0].astype(int)
c["slot"] = slot(c)
recent = c[c.year.between(2023, 2025)]  # three full years, the same the current windows come from
YRS = 3


def accuracy():
    res = pd.read_json(DATA / "processed" / "results.json", typ="series")
    yrs = pd.DataFrame(res["years"])
    long = pd.concat([yrs.assign(list="Today's list (baseline)", share=yrs.today_share, n=yrs.today_caught),
                      yrs.assign(list="Model", share=yrs.model_share, n=yrs.model_caught)])
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    sns.barplot(long, x="year", y="share", hue="list", palette=[GRAY, BLUE], ax=ax, width=0.7, gap=0.08)
    for cont in ax.containers:
        ax.bar_label(cont, labels=[f"{v.get_height():.1%}" for v in cont], fontsize=FS, color=INK2, padding=2)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    ax.set(title="Share of next year's KSI crashes in the top 100 zones", xlabel="Year predicted", ylabel="", ylim=(0, 0.25))
    ax.legend(title="", frameon=False, loc="upper left", ncol=2)
    tie = res["years"]
    tot = sum(r["ksi_total"] for r in tie)
    save(fig, "kpi_by_year.png", f"Each year ranked from earlier years only; 2023-24 used to choose the model, 2025-26 never. "
         f"Four years: model {sum(r['model_caught'] for r in tie)} vs baseline {sum(r['today_caught'] for r in tie)} of {tot} KSI crashes.")

    model, cols, _ = chosen()
    P = fit_predict(model, cols)
    ks = [10, 25, 50, 75, 100, 125, 150, 200, 300, 500, 750, 1000]
    today = t.crashes_1y.values.astype(float)
    per_year = pd.DataFrame({label(yr): [caught(P[yr], yr, k) - caught(today, yr, k) for k in ks] for yr in TUNE + REPORT}, index=ks)
    diff, base = per_year.sum(axis=1), pd.Series([sum(caught(today, yr, k) for yr in TUNE + REPORT) for k in ks], index=ks)
    print("\nModel minus today's list, KSI crashes caught, by list size and year\n" + per_year.assign(total=diff, today=base).to_string())
    fig, ax = plt.subplots(figsize=(9, 3.6))
    bars_ = ax.bar(range(len(ks)), diff.values, width=0.65, color=[BLUE if k == TOP else LIGHT for k in ks])
    ax.bar_label(bars_, labels=[f"{diff[k]:+d}\n{diff[k] / base[k]:+.0%}" for k in ks], fontsize=FS, color=INK2, padding=2)
    ax.set_xticks(range(len(ks)), [str(k) for k in ks])
    ax.axhline(0, color=INK, lw=1)
    ax.margins(y=0.2)
    ax.set(title="Model minus today's list: KSI crashes caught, four years", xlabel=f"Zones on the list ({TOP} = WP1 KPI)",
           ylabel="KSI crashes")
    rng_ = f"{per_year.values.min():+d} to {per_year.values.max():+d}"
    save(fig, "list_size.png", f"Years {', '.join(per_year.columns)}; baseline = today's list (crashes last year); labels: extra KSI crashes "
         f"and % more than the baseline.\nOne year's difference ranges {rng_} across sizes: the dip at {TOP} is two years at 0, "
         f"not a weak size. {TOP} is the WP1 choice (patrol capacity); the model was chosen on all zones, not on any size.")


def time_plots():
    for name, key, ticks, xl in [("time_of_day.png", recent.hour // 2, SLOTS, "Two-hour slot"),
                                 ("weekday.png", recent.date.dt.day_of_week, DAYS, "Day of the week")]:
        g = recent.groupby(key).agg(crashes=("ksi", "size"), ksi=("ksi", "sum"))
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
        bars(axes[0], ticks, g.crashes / YRS, BLUE, "Crashes per year", "")
        bars(axes[1], ticks, g.ksi / YRS, ORANGE, "KSI crashes per year", "")
        axes[1].bar_label(axes[1].containers[0], labels=[f"{v:.0%}" for v in g.ksi / g.ksi.sum()], fontsize=FS, color=INK2, padding=2)
        axes[1].set_ylim(top=axes[1].get_ylim()[1] * 1.3)
        axes[1].legend(handles=[matplotlib.patches.Patch(color=ORANGE, label="% above bar = share of all KSI crashes")],
                       frameon=False, loc="upper right" if len(ticks) <= 7 else "upper left", fontsize=FS)
        bars(axes[2], ticks, 100 * g.ksi / g.crashes, AQUA, "KSI per 100 crashes", "", mean=False)
        average(axes[2], 100 * g.ksi.sum() / g.crashes.sum(), left=len(ticks) > 7)
        for ax in axes:
            ax.set_xlabel(xl)
            if len(ticks) > 7:
                plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        save(fig, name, "Madrid, 2023-2025, all crashes in the city (one crash = one num_expediente).")


def window_plots():
    w = set(windows(recent))
    for_slot = lambda s: recent.groupby("slot").agg(crashes=("ksi", "size"), ksi=("ksi", "sum")).reindex(range(84), fill_value=0)[s]
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
    for ax, col, title in [(axes[0], "crashes", "Crashes per year"), (axes[1], "ksi", "KSI crashes per year")]:
        grid = (for_slot(col).values / YRS).reshape(7, 12)
        text = np.vectorize(lambda v: f"{v / 1000:.1f}k" if v >= 1000 else f"{v:.0f}")(grid)
        sns.heatmap(grid, ax=ax, cmap=RAMP, xticklabels=SLOTS, yticklabels=DAYS, cbar_kws={"shrink": 0.8},
                    annot=text, fmt="", annot_kws={"fontsize": FS - 1}, linewidths=1, linecolor="white")
        for s in w:
            ax.add_patch(plt.Rectangle((s % 12, s // 12), 1, 1, fill=False, ec=ORANGE if DECK else INK, lw=2 if DECK else 1.6))
        ax.set(title=title, xlabel="Two-hour slot", ylabel="")
        ax.tick_params(axis="y", labelrotation=0)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    save(fig, "time_windows_week.png", f"Black boxes: the {len(w)} patrol windows, slots at or above {PQ} of crashes per slot in 2023-2025.")

    crash = for_slot("crashes")
    win_, rest = f"Patrol window (>= {PQ}, {len(w)} slots)", f"Below {PQ}, not patrolled ({84 - len(w)} slots)"
    tier = [win_ if s in w else rest for s in range(84)]
    pal = {win_: BLUE, rest: GRAY}
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.4), sharex=True)
    for ax, col, what in [(axes[0], "crashes", "crashes"), (axes[1], "ksi", "KSI crashes")]:
        sh = for_slot(col) / for_slot(col).sum()
        sns.barplot(x=list(range(84)), y=sh.values, hue=tier, hue_order=list(pal), palette=pal, ax=ax, width=0.85, dodge=False, legend=ax is axes[0])
        average(ax, 1 / 84, "average slot (1/84)")
        if col == "crashes":  # the rule itself: windows = slots at or above this line
            average(ax, sh[list(w)].min(), f"{PQ} of slots: windows are at or above this line", left=True)
            ax.get_lines()[-1].set(ls="--", color=BLUE)
        for d in range(1, 7):
            ax.axvline(d * 12 - 0.5, color=GRAY, lw=0.8)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 1))
        ax.set(title=f"Share of {what} in each two-hour slot: the {len(w)} windows (>= {PQ}, {len(w) / 84:.0%} of hours) hold "
                     f"{sh[list(w)].sum():.0%}", xlabel="", ylabel="")
    axes[0].legend(title="", frameon=False, loc="upper left", ncol=3, fontsize=FS + 1)
    axes[0].set_ylim(top=axes[0].get_ylim()[1] * 1.15)
    axes[1].set_xticks([d * 12 + 5.5 for d in range(7)], DAYS)
    save(fig, "time_windows_slots.png", "Madrid, 2023-2025, the same years the windows are picked from (so in the crashes panel the windows are the "
         "tallest bars by construction). Each day runs 00-02h ... 22-24h.")

    rows, hours = [], []
    for yr in range(2022, 2026):
        past = c[c.year.between(yr - 2, yr)]
        nxt = c[(c.year == yr + 1)]
        win = windows(past)
        hours.append(len(win) / 84)
        rows += [{"year": label(yr), "what": "KSI crashes", "share": nxt.slot[nxt.ksi].isin(win).mean()},
                 {"year": label(yr), "what": "All crashes", "share": nxt.slot.isin(win).mean()}]
    r = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    sns.barplot(r, x="year", y="share", hue="what", palette=[ORANGE, BLUE], ax=ax, width=0.7, gap=0.08)
    for cont in ax.containers:
        ax.bar_label(cont, labels=[f"{v.get_height():.0%}" for v in cont], fontsize=FS, color=INK2, padding=2)
    average(ax, np.mean(hours), None if DECK else "baseline", label=f"Baseline: {np.mean(hours):.0%}, the windows' share of the week's hours\n"
                                                  "(what the same number of random slots would catch)")
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    ax.set(title=f"Share of next year's crashes inside the patrol windows (>= {PQ})", xlabel="Year predicted", ylabel="", ylim=(0, 1.2))
    ax.legend(title="", frameon=False, loc="upper left", ncol=3, fontsize=FS + 1)
    save(fig, "time_windows_check.png", "Windows picked each year from the 3 years before (most crashes), then checked on the next year.")

    # how many slots? share of next year's KSI crashes caught by the k busiest slots of the 3 years before, k = 1 ... 84
    curves = {}
    for yr in range(2022, 2026):
        rank = c[c.year.between(yr - 2, yr)].slot.value_counts().reindex(range(84), fill_value=0).sort_values(ascending=False)
        nxt = c[(c.year == yr + 1) & c.ksi].slot
        curves[label(yr + 1)] = [nxt.isin(rank.index[:k]).mean() for k in range(85)]
    cu = pd.DataFrame(curves)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.fill_between(cu.index, cu.min(axis=1), cu.max(axis=1), color=PALE, label="Range over the 4 years")
    ax.plot(cu.index, cu.mean(axis=1), color=BLUE, lw=2, label="Busiest slots first (average of 4 years)")
    ax.plot([0, 84], [0, 1], ls=":", lw=1.5, color=INK, label="Baseline: slots picked at random")
    n = len(w)
    ax.axvline(n, color=ORANGE, lw=1.2)
    ax.annotate(f"{PQ} windows: {n} slots,\n{cu.loc[n].mean():.0%} of KSI crashes", (n, cu.loc[n].mean()), xytext=(n + 2, 0.45),
                fontsize=FS + 1, color=INK2, ha="left", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(7))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    ax.set(title="Share of next year's KSI crashes caught by the k busiest slots", xlabel="Two-hour slots patrolled per week (k)",
           ylabel="", xlim=(0, 84), ylim=(0, 1))
    ax.legend(frameon=False, loc="lower right", fontsize=FS + 1)
    gain = cu.mean(axis=1).diff(7)[7::7] * 12  # extra share per extra slot, relative to an average slot (1/84)
    print("\nKSI share caught by the k busiest slots (mean of 4 years) and what each block of 7 extra slots adds vs an average slot")
    print(pd.DataFrame({"share": cu.mean(axis=1)[7::7].round(3), "per slot vs average": gain.round(2)}).T.to_string())
    save(fig, "time_windows_curve.png", "Slots ranked by crashes in the 3 years before, checked on the next year (2023 - 2026 Jan-Sep). "
         "Steeper than the dotted line = better than random.")


def ratio_table(df, by, targets=("crashes", "ksi"), n_boot=300):
    """Observed / expected per bin, with a 90% range from resampling the rows (hours or days) of the bin."""
    out = []
    for b, g in df.groupby(by, observed=True):
        for tg in targets:
            o, e = g[tg].values, g[f"exp_{tg}"].values
            boot = [o[i].sum() / e[i].sum() for i in (rng.integers(0, len(o), len(o)) for _ in range(n_boot))]
            out.append({"bin": b, "target": {"crashes": "Crashes", "ksi": "KSI crashes"}[tg], "ratio": o.sum() / e.sum(),
                        "lo": np.percentile(boot, 5), "hi": np.percentile(boot, 95), "n": len(g)})
    return pd.DataFrame(out)


def ratio_plot(ax, r, title, unit):
    print(f"\n{title}\n" + r.assign(bin=r.bin.astype(str).str.replace("\n", " ")).round(2).to_string(index=False))
    order = list(dict.fromkeys(r.bin))
    sns.barplot(r, x="bin", y="ratio", hue="target", order=order, palette=[BLUE, ORANGE], ax=ax, width=0.7, gap=0.08)
    for cont, (_, g) in zip(ax.containers, r.groupby("target", sort=False)):
        xs = [p.get_x() + p.get_width() / 2 for p in cont]
        ax.errorbar(xs, g.ratio, yerr=[g.ratio - g.lo, g.hi - g.ratio], fmt="none", ecolor=INK2, lw=1, capsize=2)
    average(ax, 1, None)
    n = r.drop_duplicates("bin").set_index("bin").n
    ax.set_xticks(range(len(order)), [f"{b}\n{n[b]:,} {unit}" for b in order])
    ax.set(title=title, xlabel="", ylabel="Observed / expected", ylim=(0, max(1.2, r.hi.max()) * 1.2))
    ax.legend(title="", frameon=False, loc="upper left", ncol=2)


def weather_plots():
    w = pd.read_csv(fetch.weather(), parse_dates=["time"]).set_index("time")
    v = pd.read_csv(fetch.visibility(), na_values="M", parse_dates=["valid"])
    w["vis_km"] = v.set_index("valid").vsby.resample("h").min().mul(1.609).reindex(w.index)
    cc = c[c.year != 2020]
    when_ = cc.date + pd.to_timedelta(cc.hour, unit="h")
    h = w[w.index.year != 2020].join(cc.groupby(when_).agg(crashes=("ksi", "size"), ksi=("ksi", "sum"))).fillna({"crashes": 0, "ksi": 0})
    h = h[h.index <= c.date.max() + pd.Timedelta(hours=23)]
    cell = [h.index.hour, h.index.day_of_week, h.index.month]
    for tg in ("crashes", "ksi"):
        h[f"exp_{tg}"] = h.groupby(cell)[tg].transform("mean")
    note = "Madrid 2019-Sep 2026 (2020 left out). Expected = average for the same hour of day, weekday and month."

    # ponytail: snow = ERA5 snowfall > 0 (87 h), not "precipitation at <= 0 C" (20 h): Madrid snows around 0-3 C
    h["precip"] = np.select([h.snowfall > 0, h.precipitation < 0.1, h.precipitation < 1],
                            ["snow (mostly <= 3 C)", "dry", "rain, light (<1 mm/h)"], "rain, >=1 mm/h")
    h["precip"] = pd.Categorical(h.precip, ["dry", "rain, light (<1 mm/h)", "rain, >=1 mm/h", "snow (mostly <= 3 C)"])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ratio_plot(ax, ratio_table(h, "precip"), "Crashes and KSI crashes in the hour, by precipitation", "h")
    save(fig, "weather_precipitation.png", note + " Weather: Open-Meteo (ERA5), one point in the centre.\n"
         "Snow: ERA5 snowfall > 0; 41 of the 87 hours are storm Filomena (Jan 2021), when traffic stopped. "
         "Precipitation at <= 0 C: only 20 hours.")

    h["temp"] = pd.cut(h.temperature_2m, [-np.inf, 0, 5, 10, 15, 20, 25, 30, 35, np.inf],
                       labels=["<=0", "0-5", "5-10", "10-15", "15-20", "20-25", "25-30", "30-35", ">35"])
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ratio_plot(ax, ratio_table(h, "temp"), "Crashes and KSI crashes in the hour, by temperature (C)", "h")
    save(fig, "weather_temperature.png", note)

    h["vis"] = pd.cut(h.vis_km, [0, 1, 3, 5, 9.9, np.inf], labels=["<1 km", "1-3 km", "3-5 km", "5-10 km", "10 km+"])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ratio_plot(ax, ratio_table(h.dropna(subset=["vis"]), "vis"), "Crashes and KSI crashes in the hour, by visibility", "h")
    save(fig, "weather_visibility.png", note + " Visibility: METAR, Madrid-Barajas airport (lowest report of the hour).")

    d = table()
    for tg in ("crashes", "ksi"):
        d[f"exp_{tg}"] = d.groupby([d.index.day_of_week, d.index.month])[tg].transform("mean")
    d["dT"] = pd.cut(d.tmax - d.tmax_7d, [-np.inf, -5, -2, 2, 5, np.inf],
                     labels=["drop >5 C", "drop 2-5 C", "within 2 C", "rise 2-5 C", "rise >5 C"])
    d["rain"] = pd.Categorical(np.select([d.rainy == 0, d.first_rain == 1], ["dry day", "first rain after\n7+ dry days"],
                                         "rain after\nwet days"), ["dry day", "first rain after\n7+ dry days", "rain after\nwet days"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [5, 3]})
    ratio_plot(axes[0], ratio_table(d, "dT"), "By the day: max temperature vs the last 7 days", "days")
    ratio_plot(axes[1], ratio_table(d, "rain"), "By the day: rain (>=1 mm) after dry or wet days", "days")
    save(fig, "weather_change.png", "Madrid 2019-Sep 2026 (2020 left out). Expected = average for the same weekday and month.")

    names = {"Despejado": "clear", "Nublado": "cloudy", "Lluvia débil": "light rain", "LLuvia intensa": "heavy rain",
             "Nevando": "snow or hail", "Granizando": "snow or hail"}
    k = c.assign(w=c.weather.map(names)).dropna(subset=["w"])
    rows = []
    for b, g in k.groupby("w"):
        boot = [g.ksi.values[rng.integers(0, len(g), len(g))].mean() for _ in range(300)]
        rows.append({"w": b, "ksi100": 100 * g.ksi.mean(), "lo": 100 * np.percentile(boot, 5), "hi": 100 * np.percentile(boot, 95), "n": len(g)})
    r = pd.DataFrame(rows).set_index("w").loc[["clear", "cloudy", "light rain", "heavy rain", "snow or hail"]]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    sns.barplot(x=r.index, y=r.ksi100, color=ORANGE, ax=ax, width=0.6)
    ax.errorbar(range(len(r)), r.ksi100, yerr=[r.ksi100 - r.lo, r.hi - r.ksi100], fmt="none", ecolor=INK2, lw=1, capsize=3)
    average(ax, 100 * k.ksi.mean())
    ax.set_xticks(range(len(r)), [f"{i}\n{n:,} crashes" for i, n in zip(r.index, r.n)])
    ax.set(title="KSI per 100 crashes, by the weather in the police report", xlabel="", ylabel="")
    save(fig, "weather_reported.png", "Madrid 2019-Sep 2026, crashes with the weather recorded (unknown/blank left out).")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    accuracy()
    time_plots()
    window_plots()
    weather_plots()
    print(f"-> {OUT.relative_to(OUT.parents[1])}/")
