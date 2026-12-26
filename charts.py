"""Part C, Task 5: three chart functions. Each returns a matplotlib Figure; no file is ever saved."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
LEAK_COLUMNS = ["retention_offer_declined"]  # recorded at cancellation, so left out of the title's finding


def chart_city_bar(tickets):
    """Mean resolution hours of the four metro cities, as bars (audience: care operations managers)."""
    closed = tickets[tickets["resolution_hours"].notna() & tickets["city"].isin(METROS)]
    means = closed.groupby("city")["resolution_hours"].mean().reindex(METROS)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values, color="#4C72B0")
    ax.set_ylim(bottom=0)  # bars encode length, so the axis must start at zero
    for x, v in enumerate(means.values):
        ax.text(x, v, "%.1f" % v, ha="center", va="bottom")
    worst, best = means.idxmax(), means.idxmin()
    ax.set_title("%s tickets take %.1f hours on average, %.1f more than %s" %
                 (worst, means.max(), means.max() - means.min(), best))
    ax.set_ylabel("Mean resolution hours")
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    """Distribution of resolution_hours (audience: the care manager who promises a resolution time)."""
    hours = tickets["resolution_hours"].dropna()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(hours, bins=30, color="#55A868")
    ax.axvline(hours.median(), color="black", linestyle="--")
    ax.set_title("Median ticket closes in %.1f hours but the mean is %.1f: a long slow tail" %
                 (hours.median(), hours.mean()))
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Tickets")
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    """Correlation matrix of the numeric columns of subscriber_features.csv (audience: the churn modeller)."""
    num = features.select_dtypes(include="number")
    corr = num.corr()
    others = corr["churned"].drop(["churned"] + [c for c in LEAK_COLUMNS if c in corr.index])
    top = others.abs().idxmax()
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticklabels(corr.columns)
    fig.colorbar(im, ax=ax)
    ax.set_title("%s has the strongest link to churn (r = %.2f)" % (top, others[top]))
    fig.tight_layout()
    return fig
