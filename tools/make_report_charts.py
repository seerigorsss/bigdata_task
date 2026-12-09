#!/usr/bin/env python3
"""Графики для report.md (img/fig_*.png).

CLI:
    python tools/make_report_charts.py --data data/ \
        --holdout-preds preds_holdout.parquet --shifted-preds preds_shifted.parquet

--data           папка с train / holdout / holdout_shifted (+ holdout_labels.parquet
                 из tools/holdout_proxy_labels.py)
--*-preds        вывод predict.py финальной модели

Числа, которые не пересчитываются из данных (замеры времени, таблица
experiments/leak_check.py, агрегаты Spark UI), вынесены в константы ниже
с указанием источника.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score, precision_recall_curve, roc_auc_score, roc_curve,
)

# --- палитра (light): категориальные слоты 1-3 проходят all-pairs CVD-проверку
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY = "#b4b4b4"          # приглушённые («остальные») марки
INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
# Цвет следует за набором данных во всех графиках:
C_TRAIN, C_HOLD, C_SHIFT = BLUE, AQUA, ORANGE

# --- замеры, которых нет в данных -----------------------------------------
# experiments/leak_check.py (GBT depth 3, 60 итераций, веса классов)
LEAK_VARIANTS = ["без утечек\n(сдача)", "+ AvgMonthlyCharge", "+ AvgMonthlyCharge\n+ SupportInteractions"]
LEAK_VAL_PR = [0.5264, 0.9977, 1.0000]      # 20% train, настоящие метки
LEAK_HOLD_PR = [0.5188, 0.9980, 1.0000]     # holdout, восстановленные метки
LEAK_HOLD_POS = [0.419, 0.270, 0.269]       # доля prediction=1
LEAK_SHIFT_POS = [0.314, 0.028, 0.597]
# train.py, финальный прогон: CrossValidator.avgMetrics
CV_GRID = [("depth 3, 30 итер.", 0.5228), ("depth 3, 60 итер.", 0.5229),
           ("depth 5, 30 итер.", 0.5193), ("depth 5, 60 итер.", 0.5175)]
CV_BEST = 1
# Одно обучение GBT (depth 3, 30 итер., 80 тыс. строк) при разном числе партиций
FIT_BY_PARTS = [(200, 142.8), (8, 19.0), (4, 17.4), (2, 14.8)]
# train.py, финальный прогон: [timing] + elapsed 196.2 с
PHASES = [("CrossValidator.fit\n(12 обучений + 1)", 177.9), ("загрузка, FE, EDA", 9.3),
          ("старт Spark и прочее", 5.8), ("сохранение модели", 1.8), ("оценка holdout", 1.4)]
BUDGET = 900
# Spark History Server, /api/v1/.../stages финального прогона: сумма по
# stage одного типа (wall = completion - submission; executor run time)
STAGE_GROUPS = [  # (имя, число stage, Σ wall, с, Σ executor run time, с)
    ("mapPartitions\nRandomForest.scala:646", 2340, 140.3, 114.1),
    ("collectAsMap\nRandomForest.scala:665", 2353, 50.8, 7.1),
    ("AQE / repartition\nshuffle-stage", 48, 5.7, 4.9),
    ("aggregate\nDecisionTreeMetadata", 13, 5.4, 6.9),
    ("flatMap\nRandomForest.scala:1041", 13, 5.1, 6.1),
    ("map\nBinaryClassificationMetrics", 12, 4.1, 6.9),
]


def setup_style() -> None:
    fam = "DejaVu Sans"
    for f in font_manager.findSystemFonts():
        if Path(f).name.startswith("Inter-Regular"):
            font_manager.fontManager.addfont(f)
            fam = font_manager.FontProperties(fname=f).get_name()
            break
    for f in font_manager.findSystemFonts():
        if Path(f).name.startswith(("Inter-SemiBold", "Inter-Medium")):
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({
        "font.family": fam, "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.titlepad": 10, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 1, "axes.grid": False,
        "grid.color": GRID, "grid.linewidth": 1, "grid.linestyle": "-",
        "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "legend.fontsize": 9.5,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.dpi": 180, "savefig.bbox": "tight", "savefig.pad_inches": 0.25,
        "lines.linewidth": 2, "lines.solid_capstyle": "round",
    })


def clean(ax, grid_axis: str | None = "x", keep: tuple[str, ...] = ("bottom",)) -> None:
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)
    if grid_axis:
        ax.grid(True, axis=grid_axis)
        ax.set_axisbelow(True)


def comma(ax, which: str = "both") -> None:
    """Десятичная запятая на осях: 0,2 вместо 0.2."""
    fmt = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
    if which in ("x", "both"):
        ax.xaxis.set_major_formatter(fmt)
    if which in ("y", "both"):
        ax.yaxis.set_major_formatter(fmt)


def pct(v: float, digits: int = 1) -> str:
    return f"{v * 100:.{digits}f}%".replace(".", ",")


def suptitle(fig, title: str, sub: str | None = None) -> None:
    fig.text(0.01, 1.0, title, fontsize=13, fontweight="semibold", color=INK,
             ha="left", va="bottom", transform=fig.transFigure)
    if sub:
        fig.text(0.01, 0.985, sub, fontsize=9.5, color=INK2, ha="left", va="top",
                 transform=fig.transFigure)


def hbars(ax, labels, values, color=BLUE, colors=None, fmt=pct, height=0.5,
          xmax=None, label_vals=True, inside=False) -> None:
    y = np.arange(len(labels))
    ax.barh(y, values, height=height, color=colors or color, edgecolor="white", linewidth=0)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    top = xmax or max(values) * 1.22
    ax.set_xlim(0, top)
    if label_vals:
        for yi, v in zip(y, values):
            if inside:  # подпись внутри конца полосы: не пересекается с линиями-ориентирами
                ax.text(v - top * 0.015, yi, fmt(v), va="center", ha="right", fontsize=9,
                        color="white", fontweight="semibold")
            else:
                ax.text(v + top * 0.015, yi, fmt(v), va="center", ha="left", fontsize=9, color=INK)
    clean(ax, grid_axis="x")


def grouped_hbars(ax, labels, series: list[tuple[str, list[float], str]], fmt=pct,
                  xmax=None, label_vals=True, bar_h=0.26) -> None:
    n = len(series)
    y = np.arange(len(labels))
    offs = (np.arange(n) - (n - 1) / 2) * (bar_h + 0.04)
    allv = [v for _, vals, _ in series for v in vals if v is not None and not np.isnan(v)]
    top = xmax or max(allv) * 1.25
    for (name, vals, col), o in zip(series, offs):
        vv = np.array([np.nan if v is None else v for v in vals], dtype=float)
        ax.barh(y + o, np.nan_to_num(vv), height=bar_h, color=col, label=name, linewidth=0)
        if label_vals:
            for yi, v in zip(y + o, vv):
                if not np.isnan(v):
                    ax.text(v + top * 0.012, yi, fmt(v), va="center", ha="left",
                            fontsize=8.5, color=INK)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, top)
    clean(ax, grid_axis="x")


def parse_tenure(s: str) -> float:
    s = s.strip().lower()
    if s == "":
        return np.nan
    if re.fullmatch(r"\d+", s):
        return float(s)
    y = re.search(r"(\d+)\s*y", s)
    m = re.search(r"(\d+)\s*m", s)
    return (int(y.group(1)) if y else 0) * 12.0 + (int(m.group(1)) if m else 0)


def tenure_format(s: str) -> str:
    f = re.sub(r"\d+", "N", s)
    return {"Ny Nm": "2y 10m", "Nm": "10m", "Ny": "4y", "N years N months": "5 years 7 months",
            "N months": "11 months", "N": "18 (голое число)", "": "пусто"}.get(f, f)


# ---------------------------------------------------------------------------

def fig_eda_segments(tr: pd.DataFrame, out: Path) -> None:
    rate = tr.Churn.mean()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1, 1.1, 1.5]})
    by_c = tr.groupby("ContractType").Churn.mean().sort_values(ascending=False)
    by_p = tr.groupby("PaymentMethod").Churn.mean().sort_values(ascending=False)
    for ax, s, title in [(axes[0], by_c, "ContractType"), (axes[1], by_p, "PaymentMethod")]:
        hbars(ax, list(s.index), list(s.values), xmax=0.45, inside=True)
        ax.axvline(rate, color=INK2, lw=1, zorder=0)
        ax.set_title(title)
        ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4], ["0", "10%", "20%", "30%", "40%"])
    bins = [-1, 0, 6, 12, 24, 36, 48, 60, 72]
    names = ["0", "1–6", "7–12", "13–24", "25–36", "37–48", "49–60", "61–71"]
    b = pd.cut(tr.tenure, bins=bins, labels=names)
    s = tr.groupby(b, observed=True).Churn.mean()
    ax = axes[2]
    x = np.arange(len(s))
    ax.bar(x, s.values, width=0.55, color=BLUE, linewidth=0)
    for i in (0, int(np.argmin(s.values))):
        ax.text(x[i], s.values[i] + 0.012, pct(s.values[i]), ha="center", fontsize=9)
    ax.axhline(rate, color=INK2, lw=1)
    ax.set_xticks(x, names)
    ax.set_xlabel("tenure, месяцев")
    ax.set_ylim(0, 0.55)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5], ["0", "10%", "20%", "30%", "40%", "50%"])
    clean(ax, grid_axis="y")
    ax.set_title("tenure (после парсинга TenureLabel)")
    suptitle(fig, "Доля ушедших по сегментам",
             "train, n = 100 000; линия — средний churn 26,5%")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out)
    plt.close(fig)


def fig_shift(tr: pd.DataFrame, sh: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.4))
    names = [("train", tr, C_TRAIN), ("holdout_shifted", sh, C_SHIFT)]

    def shares(col_fn, order):
        res = []
        for name, d, c in names:
            vc = col_fn(d).value_counts(normalize=True)
            res.append((name, [vc.get(k, np.nan) for k in order], c))
        return res

    fmt_order = ["2y 10m", "10m", "4y", "5 years 7 months", "18 (голое число)", "11 months", "пусто"]
    grouped_hbars(axes[0, 0], fmt_order, shares(lambda d: d.TenureLabel.map(tenure_format), fmt_order),
                  xmax=0.85)
    axes[0, 0].set_title("Форматы TenureLabel (пример значения)")
    pay_order = ["Electronic check", "Mailed check", "Bank transfer", "Credit card",
                 "Crypto", "Mobile wallet", "Prepaid card"]
    grouped_hbars(axes[0, 1], pay_order, shares(lambda d: d.PaymentMethod, pay_order), xmax=0.45)
    axes[0, 1].set_title("PaymentMethod")
    con_order = ["Month-to-month", "One year", "Two year"]
    grouped_hbars(axes[1, 0], con_order, shares(lambda d: d.ContractType, con_order), xmax=0.7)
    axes[1, 0].set_title("ContractType")
    for a in (axes[0, 0], axes[0, 1], axes[1, 0]):
        a.set_xticks([])
        a.spines["bottom"].set_visible(False)
        a.grid(False)
    ax = axes[1, 1]
    edges = np.arange(15, 155, 5)
    for name, d, c in names:
        ax.hist(d.MonthlyFee, bins=edges, density=True, histtype="step", color=c, lw=2,
                label=name)
    ax.axvline(140, color=INK2, lw=1)
    ax.text(141, ax.get_ylim()[1] * 0.92, "max в train = 140", color=INK2, fontsize=8.5)
    ax.set_xlabel("MonthlyFee")
    ax.set_yticks([])
    clean(ax, grid_axis=None)
    ax.set_title("MonthlyFee (плотность)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.0))
    suptitle(fig, "Чем holdout_shifted отличается от train",
             "доля строк; holdout совпадает с train по всем колонкам и здесь не показан")
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.5, w_pad=3)
    fig.savefig(out)
    plt.close(fig)


def fig_totalcharges(tr: pd.DataFrame, out: Path) -> None:
    known = tr[tr.tc.notna() & (tr.tenure > 0)]
    smp = known.sample(5000, random_state=0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    ax = axes[0]
    ax.scatter(smp.MonthlyFee * smp.tenure, smp.tc, s=9, color=BLUE, alpha=0.35, linewidths=0)
    lim = [0, 10200]
    ax.plot(lim, lim, color=INK2, lw=1)
    ax.text(9000, 8200, "y = x", color=INK2, fontsize=9, ha="left", va="top")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("MonthlyFee × tenure_months")
    ax.set_ylabel("TotalCharges")
    clean(ax, grid_axis="both", keep=("bottom", "left"))
    ax.set_title("TotalCharges = MonthlyFee × tenure")
    ax = axes[1]
    err = (known.tc / (known.MonthlyFee * known.tenure) - 1) * 100
    ax.hist(err, bins=np.linspace(-0.03, 0.03, 61), color=BLUE, linewidth=0, rwidth=0.85)
    ax.set_xlabel("отклонение от MonthlyFee × tenure, %")
    comma(ax, "x")
    ax.set_yticks([])
    clean(ax, grid_axis=None)
    ax.set_title(f"Отклонение: от {err.min():.3f}% до +{err.max():.3f}%".replace(".", ","))
    suptitle(fig, "Почему пустой TotalCharges заполняем как MonthlyFee × tenure",
             "train, строки с известными TotalCharges и tenure > 0 (n = "
             + f"{len(known):,}".replace(",", " ") + "); слева случайные 5 000 точек")
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=3)
    fig.savefig(out)
    plt.close(fig)


def fig_leaks(tr: pd.DataFrame, ho: pd.DataFrame, sh: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1.15, 1, 1.15]})
    bins = np.linspace(0.4, 2.1, 69)
    ax = axes[0]
    r = tr.AvgMonthlyCharge / tr.MonthlyFee
    ax.hist(r[tr.Churn == 0], bins=bins, histtype="step", lw=2, color=GRAY, label="остались (Churn = 0)")
    ax.hist(r[tr.Churn == 1], bins=bins, histtype="step", lw=2, color=C_TRAIN, label="ушли (Churn = 1)")
    ax.legend(loc="upper right")
    ax.set_title("AvgMonthlyCharge / MonthlyFee, train")
    ax.set_xlabel("отношение")
    ax.set_xticks([0.5, 1.0, 1.5, 2.0])
    comma(ax, "x")
    ax.set_yticks([])
    clean(ax, grid_axis=None)
    ax = axes[1]
    ax.hist(sh.AvgMonthlyCharge / sh.MonthlyFee, bins=bins, histtype="step", lw=2, color=C_SHIFT)
    ax.set_title("То же, holdout_shifted")
    ax.set_xticks([0.5, 1.0, 1.5, 2.0])
    comma(ax, "x")
    ax.text(1.45, ax.get_ylim()[1] * 0.6, "пика на 1,5 нет:\nутечка сломана", color=INK2,
            fontsize=9)
    ax.set_xlabel("отношение")
    ax.set_yticks([])
    clean(ax, grid_axis=None)
    order = ["Month-to-month", "One year", "Two year"]
    ser = []
    for name, d, c in [("train", tr, C_TRAIN), ("holdout", ho, C_HOLD), ("holdout_shifted", sh, C_SHIFT)]:
        s = d.groupby("ContractType").SupportInteractions.apply(lambda x: x.notna().mean())
        ser.append((name, [s[k] for k in order], c))
    grouped_hbars(axes[2], order, ser, xmax=0.78, bar_h=0.22)
    axes[2].set_title('Доля SupportInteractions = "reason"')
    axes[2].set_xticks([])
    axes[2].spines["bottom"].set_visible(False)
    axes[2].grid(False)
    axes[2].legend(loc="upper left", bbox_to_anchor=(0.0, -0.02), ncol=3)
    suptitle(fig, "Две утечки целевой переменной",
             'в train "reason" стоит ровно у ушедших (26 489 из 26 489), поэтому его доля '
             "в сегменте равна churn rate")
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=3)
    fig.savefig(out)
    plt.close(fig)


def fig_leak_experiment(out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.9))
    grouped_hbars(axes[0], LEAK_VARIANTS,
                  [("20% train (настоящие метки)", LEAK_VAL_PR, C_TRAIN),
                   ("holdout (восстановленные метки)", LEAK_HOLD_PR, C_HOLD)],
                  fmt=lambda v: f"{v:.3f}".replace(".", ","), xmax=1.22, bar_h=0.3)
    axes[0].set_title("PR-AUC")
    axes[0].set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0,25", "0,5", "0,75", "1"])
    axes[0].legend(loc="lower right", bbox_to_anchor=(1.0, -0.42), ncol=2)
    grouped_hbars(axes[1], LEAK_VARIANTS,
                  [("holdout", LEAK_HOLD_POS, C_HOLD), ("holdout_shifted", LEAK_SHIFT_POS, C_SHIFT)],
                  xmax=0.8, bar_h=0.3)
    axes[1].set_yticklabels([])
    axes[1].set_title("Доля строк с prediction = 1")
    axes[1].set_xticks([0, 0.2, 0.4, 0.6], ["0", "20%", "40%", "60%"])
    axes[1].legend(loc="lower right", bbox_to_anchor=(1.0, -0.42), ncol=2)
    suptitle(fig, "Что будет, если оставить утечки",
             "тот же Pipeline (GBT, depth 3, 60 итераций); на shifted меток нет, "
             "видно только поведение модели")
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=3)
    fig.savefig(out)
    plt.close(fig)


def fig_model(hold: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1.05, 1, 1]})
    ax = axes[0]
    labels = [n for n, _ in CV_GRID]
    vals = [v for _, v in CV_GRID]
    y = np.arange(len(labels))
    cols = [BLUE if i == CV_BEST else GRAY for i in range(len(vals))]
    ax.hlines(y, 0.514, vals, color=GRID, lw=1)
    ax.scatter(vals, y, s=70, color=cols, zorder=3, edgecolors="white", linewidths=2)
    for yi, v in zip(y, vals):
        ax.text(v + 0.0004, yi, f"{v:.4f}".replace(".", ","), va="center", fontsize=9)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0.514, 0.526)
    ax.set_xticks([0.515, 0.52, 0.525], ["0,515", "0,520", "0,525"])
    clean(ax, grid_axis="x")
    ax.set_title("CV PR-AUC по сетке (3 фолда)")
    ax.text(0.514, 3.75, "ось обрезана: разброс 0,005", color=INK2, fontsize=8.5)

    yt, sc = hold.Churn.values, hold.probability.values
    prev = yt.mean()
    ap = average_precision_score(yt, sc)
    p, r, _ = precision_recall_curve(yt, sc)
    keep = r > 0  # точки recall = 0 рисуют вертикальный отрезок по оси y
    p, r = p[keep], r[keep]
    ax = axes[1]
    ax.plot(r, p, color=BLUE, lw=2)
    ax.axhline(prev, color=INK2, lw=1)
    ax.text(0.02, prev - 0.03, f"«всегда 0» = доля класса {prev:.3f}".replace(".", ","),
            ha="left", va="top", color=INK2, fontsize=8.5)
    ax.text(0.5, 0.82, f"PR-AUC = {ap:.3f}".replace(".", ","), fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    clean(ax, grid_axis="both", keep=("bottom", "left"))
    ax.set_title("PR-кривая, holdout")
    comma(ax)
    fpr, tpr, _ = roc_curve(yt, sc)
    ax = axes[2]
    ax.plot(fpr, tpr, color=BLUE, lw=2)
    ax.plot([0, 1], [0, 1], color=INK2, lw=1)
    ax.text(0.62, 0.5, "«всегда 0» = 0,5", color=INK2, fontsize=8.5, rotation=0)
    ax.text(0.45, 0.2, f"ROC-AUC = {roc_auc_score(yt, sc):.3f}".replace(".", ","), fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    clean(ax, grid_axis="both", keep=("bottom", "left"))
    ax.set_title("ROC-кривая, holdout")
    comma(ax)
    suptitle(fig, "Качество модели",
             "holdout — по меткам, восстановленным из SupportInteractions "
             "(tools/holdout_proxy_labels.py)")
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=3)
    fig.savefig(out)
    plt.close(fig)


def fig_shifted(ho_raw, sh_raw, hold_p, shift_p, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    bins = np.linspace(0, 1, 41)
    ax.hist(hold_p.probability, bins=bins, density=True, histtype="step", lw=2, color=C_HOLD,
            label=f"holdout: prediction=1 у {pct(hold_p.prediction.mean())}")
    ax.hist(shift_p.probability, bins=bins, density=True, histtype="step", lw=2, color=C_SHIFT,
            label=f"holdout_shifted: prediction=1 у {pct(shift_p.prediction.mean())}")
    ax.axvline(0.5, color=INK2, lw=1)
    ax.set_xlabel("P(Churn = 1) — колонка probability из predict.py")
    ax.set_yticks([])
    clean(ax, grid_axis=None)
    ax.legend(loc="upper right")
    ax.set_title("Распределение скоринга")
    comma(ax, "x")
    order = ["Electronic check", "Mailed check", "Bank transfer", "Credit card",
             "Crypto", "Mobile wallet", "Prepaid card"]
    ser = []
    for name, raw, pr, c in [("holdout", ho_raw, hold_p, C_HOLD),
                             ("holdout_shifted", sh_raw, shift_p, C_SHIFT)]:
        m = raw[["id", "PaymentMethod"]].merge(pr, on="id")
        s = m.groupby("PaymentMethod").probability.mean()
        ser.append((name, [s.get(k, np.nan) for k in order], c))
    grouped_hbars(axes[1], order, ser, fmt=lambda v: f"{v:.2f}".replace(".", ","), xmax=0.72,
                  bar_h=0.3)
    axes[1].set_xticks([])
    axes[1].spines["bottom"].set_visible(False)
    axes[1].grid(False)
    axes[1].set_title("Средняя P(Churn = 1) по PaymentMethod")
    axes[1].text(0.0, 7.05, "новые категории модель кодирует нулевым one-hot вектором",
                 color=INK2, fontsize=8.5, va="top")
    suptitle(fig, "Как модель ведёт себя на holdout_shifted",
             "меток shifted нет; скоринг ниже, потому что в shifted меньше Month-to-month")
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=3)
    fig.savefig(out)
    plt.close(fig)


def fig_spark_stages(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.6))
    labels = [f"{n}  ·  {k:,} stage".replace(",", " ") for n, k, _, _ in STAGE_GROUPS]
    grouped_hbars(ax, labels,
                  [("Σ wall time (submission → completion)", [w for *_, w, _ in STAGE_GROUPS], BLUE),
                   ("Σ executor run time", [e for *_, e in STAGE_GROUPS], AQUA)],
                  fmt=lambda v: f"{v:.0f} с" if v >= 10 else f"{v:.1f} с".replace(".", ","),
                  xmax=165, bar_h=0.3)
    ax.set_xlabel("секунды (у двух моделей CV время перекрывается)")
    ax.legend(loc="lower right")
    suptitle(fig, "Куда уходит время: stage по типам",
             "Spark UI финального прогона train.py, 4 891 stage; почти всё — построение деревьев GBT")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out)
    plt.close(fig)


def fig_optimization(out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1, 1.25]})
    word = {2: "2 партиции", 4: "4 партиции", 8: "8 партиций", 200: "200 (по умолчанию)"}
    labels = [word.get(p, f"{p} партиций") for p, _ in FIT_BY_PARTS]
    vals = [t for _, t in FIT_BY_PARTS]
    cols = [BLUE if p == 2 else GRAY for p, _ in FIT_BY_PARTS]
    hbars(axes[0], labels, vals, colors=cols, fmt=lambda v: f"{v:.1f} с".replace(".", ","),
          xmax=175)
    axes[0].set_title("Одно обучение GBT vs число партиций")
    axes[0].set_xlabel("секунды; синим — выбранное значение (= числу ядер)")
    hbars(axes[1], [n for n, _ in PHASES], [t for _, t in PHASES],
          fmt=lambda v: f"{v:.0f} с" if v >= 10 else f"{v:.1f} с".replace(".", ","), xmax=215)
    axes[1].set_title(f"train.py по фазам: {sum(t for _, t in PHASES):.0f} с из {BUDGET}")
    axes[1].set_xlabel("секунды")
    suptitle(fig, "Время работы",
             "2 ядра, local[*]; одно обучение — depth 3, 30 итераций, 80 тыс. строк")
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=4)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--holdout-preds", required=True)
    ap.add_argument("--shifted-preds", required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "img"))
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    setup_style()

    tr = pd.read_parquet(data / "train.parquet")
    ho = pd.read_parquet(data / "holdout.parquet")
    sh = pd.read_parquet(data / "holdout_shifted.parquet")
    for d in (tr, ho, sh):
        d["tenure"] = d.TenureLabel.map(parse_tenure)
        d["tc"] = pd.to_numeric(d.TotalCharges.str.strip().replace("", np.nan))
    labels = pd.read_parquet(data / "holdout_labels.parquet")
    hold_p = pd.read_parquet(args.holdout_preds)
    shift_p = pd.read_parquet(args.shifted_preds)

    fig_eda_segments(tr, out / "fig_eda_churn.png")
    fig_shift(tr, sh, out / "fig_eda_shift.png")
    fig_totalcharges(tr, out / "fig_fe_totalcharges.png")
    fig_leaks(tr, ho, sh, out / "fig_leaks.png")
    fig_leak_experiment(out / "fig_leak_experiment.png")
    fig_model(hold_p.merge(labels, on="id"), out / "fig_model.png")
    fig_shifted(ho, sh, hold_p, shift_p, out / "fig_shifted.png")
    fig_spark_stages(out / "fig_spark_stages.png")
    fig_optimization(out / "fig_optimization.png")
    print("charts ->", out)


if __name__ == "__main__":
    main()
