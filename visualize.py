"""
CodeAlpha Data Analytics Internship - Task 3: Data Visualization
Builds six portfolio charts and one dashboard from data/books.csv.
Outputs go to outputs/figures/.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import seaborn as sns
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "books.csv"
FIG_DIR = ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {"navy": "#264653", "teal": "#2a9d8f", "sand": "#e9c46a", "orange": "#f4a261", "red": "#e76f51"}
PALETTE = list(COLORS.values())
BG = "#ffffff"
TEXT = "#1d1d1f"
GRID = "#e6e6e6"

sns.set_theme(style="whitegrid", rc={
    "axes.facecolor": BG, "figure.facecolor": BG, "axes.edgecolor": "#cccccc",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.labelcolor": TEXT,
    "xtick.color": TEXT, "ytick.color": TEXT, "text.color": TEXT,
    "axes.titlesize": 13, "axes.titleweight": "bold", "font.family": "DejaVu Sans",
})


def style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, pad=10)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    sns.despine(ax=ax)


def save(fig, name):
    fig.savefig(FIG_DIR / name, dpi=170, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  chart saved: {name}")


def main():
    df = pd.read_csv(DATA)
    cat_counts = df["category"].value_counts()
    cat_price = (df[df["category"].isin(cat_counts[cat_counts >= 5].index)]
                 .groupby("category", observed=True)["price_gbp"]
                 .agg(["count", "mean"]).sort_values("mean", ascending=False))
    rating_counts = df["rating"].value_counts().sort_index()

    # ---------- Fig 1: price distribution ----------
    fig, ax = plt.subplots(figsize=(9, 5.2))
    sns.histplot(df["price_gbp"], bins=20, kde=True, color=COLORS["teal"], edgecolor="white", ax=ax)
    mean, median = df["price_gbp"].mean(), df["price_gbp"].median()
    ax.axvline(mean, color=COLORS["red"], ls="--", lw=2)
    ax.axvline(median, color=COLORS["navy"], ls=":", lw=2)
    ax.text(mean + 0.6, ax.get_ylim()[1] * 0.92, f"Mean GBP {mean:.2f}", color=COLORS["red"], fontweight="bold")
    ax.text(median - 0.6, ax.get_ylim()[1] * 0.80, f"Median GBP {median:.2f}", color=COLORS["navy"],
            fontweight="bold", ha="right")
    style(ax, f"How much do books cost?  |  n = {len(df)} books", "Price (GBP)", "Number of books")
    save(fig, "fig1_price_distribution.png")

    # ---------- Fig 2: rating share donut ----------
    fig, ax = plt.subplots(figsize=(7.2, 6))
    wedges, _, autotexts = ax.pie(
        rating_counts.values, labels=[f"{i} star" for i in rating_counts.index],
        colors=PALETTE, autopct="%1.1f%%", startangle=90, pctdistance=0.78,
        wedgeprops=dict(width=0.42, edgecolor="white", linewidth=2))
    for t in autotexts:
        t.set_color("white" if t.get_text() in ("19.0%", "24.5%", "20.5%", "18.5%", "17.5%") else TEXT)
        t.set_fontweight("bold")
        t.set_fontsize(10)
    ax.text(0, 0.05, f"{df['rating'].mean():.2f}", ha="center", va="center", fontsize=26, fontweight="bold", color=COLORS["navy"])
    ax.text(0, -0.16, "avg rating", ha="center", va="center", fontsize=11, color="#666666")
    ax.set_title("Rating mix: books are spread evenly across 1-5 stars", fontsize=13, fontweight="bold", pad=14)
    save(fig, "fig2_rating_share.png")

    # ---------- Fig 3: average price of top categories ----------
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    cp = cat_price.head(10).iloc[::-1]
    bars = ax.barh(cp.index, cp["mean"], color=[COLORS["orange"] if i == len(cp) - 1 else COLORS["navy"] for i in range(len(cp))])
    for b, (avg, n) in zip(bars, zip(cp["mean"], cp["count"])):
        ax.text(avg + 0.9, b.get_y() + b.get_height() / 2, f"GBP {avg:.2f}  (n={int(n)})", va="center", fontsize=9.5,
                zorder=6, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
    ax.axvline(df["price_gbp"].mean(), color=COLORS["red"], ls="--", lw=1.6, zorder=1,
               label=f"Overall mean GBP {df['price_gbp'].mean():.2f}")
    ax.set_xlim(0, cp["mean"].max() * 1.38)
    style(ax, "Priciest categories  |  average price, categories with 5+ books", "Average price (GBP)")
    ax.set_ylim(-0.6, len(cp) - 0.4)
    ax.legend(loc="lower right", frameon=False, fontsize=9.5, labelcolor=COLORS["red"])
    save(fig, "fig3_category_price.png")

    # ---------- Fig 4: price vs stock ----------
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    sns.scatterplot(data=df, x="stock_count", y="price_gbp", hue="rating", palette=PALETTE,
                    s=70, alpha=0.85, edgecolor="white", linewidth=0.6, ax=ax)
    rho = df["price_gbp"].corr(df["stock_count"], method="spearman")
    ax.text(0.01, 0.97, f"Spearman rho = {rho:.2f}  (weak relation)", transform=ax.transAxes,
            fontsize=10, va="top", bbox=dict(boxstyle="round,pad=0.4", fc="#f5f5f5", ec="#dddddd"))
    ax.legend(title="Stars", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    ax.set_xticks(range(15, 23, 1))
    style(ax, "Price vs copies in stock  |  no strong link", "Copies in stock", "Price (GBP)")
    save(fig, "fig4_price_vs_stock.png")

    # ---------- Fig 5: price by rating ----------
    fig, ax = plt.subplots(figsize=(9, 5.4))
    sns.boxplot(data=df, x="rating", y="price_gbp", hue="rating", palette=PALETTE, legend=False,
                width=0.55, fliersize=0, boxprops=dict(alpha=0.85), ax=ax)
    sns.stripplot(data=df, x="rating", y="price_gbp", color="#222222", alpha=0.35, size=3.5, jitter=0.18, ax=ax)
    means = df.groupby("rating")["price_gbp"].mean()
    for i, v in enumerate(means.values):
        ax.plot(i, v, marker="D", color=COLORS["red"], ms=7, zorder=5, mec="white")
    ax.plot([], [], marker="D", color=COLORS["red"], ls="none", ms=8, label="Group mean")
    ax.legend(frameon=False, loc="upper right")
    style(ax, "Price by star rating  |  rating does not drive price", "Rating (stars)", "Price (GBP)")
    save(fig, "fig5_price_by_rating.png")

    # ---------- Fig 6: top categories by count ----------
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    tc = cat_counts.head(12).iloc[::-1]
    bars = ax.barh(tc.index, tc.values, color=COLORS["teal"])
    bars[-1].set_color(COLORS["red"])
    for b, v in zip(bars, tc.values):
        ax.text(v + 0.4, b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=9.5)
    ax.set_xlim(0, tc.max() * 1.18)
    style(ax, "Where the catalogue is crowded  |  books per category (top 12)", "Number of books")
    save(fig, "fig6_top_categories.png")

    # ---------- Dashboard ----------
    fig = plt.figure(figsize=(18, 11))
    fig.suptitle("Book Market Dashboard  -  books.toscrape.com sample (200 books, 36 categories)",
                 fontsize=20, fontweight="bold", color=COLORS["navy"], y=0.985)
    gs = fig.add_gridspec(3, 3, height_ratios=[0.16, 1, 1], hspace=0.42, wspace=0.28,
                          left=0.06, right=0.97, top=0.93, bottom=0.105)

    # KPI cards row
    kpis = [
        ("Books analysed", f"{len(df)}", COLORS["navy"]),
        ("Categories", f"{df['category'].nunique()}", COLORS["teal"]),
        ("Average price", f"GBP {df['price_gbp'].mean():.2f}", COLORS["orange"]),
        ("Average rating", f"{df['rating'].mean():.2f} / 5", COLORS["red"]),
        ("Cheapest book", f"GBP {df['price_gbp'].min():.2f}", COLORS["teal"]),
        ("Most expensive", f"GBP {df['price_gbp'].max():.2f}", COLORS["red"]),
    ]
    kpi_gs = gs[0, :].subgridspec(1, 6, wspace=0.12)
    for i, (label, value, color) in enumerate(kpis):
        ax = fig.add_subplot(kpi_gs[i])
        ax.set_facecolor("#f7f9fa")
        ax.add_patch(mpatches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.02,rounding_size=0.06",
                                             transform=ax.transAxes, fc="#f7f9fa", ec="#e3e8ea", lw=1.2,
                                             clip_on=False, zorder=0))
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.text(0.5, 0.66, value, ha="center", va="center", fontsize=19, fontweight="bold", color=color, transform=ax.transAxes)
        ax.text(0.5, 0.24, label.upper(), ha="center", va="center", fontsize=8.5, color="#667085",
                fontweight="bold", transform=ax.transAxes)

    # Row 1: price histogram | donut
    ax1 = fig.add_subplot(gs[1, :2])
    sns.histplot(df["price_gbp"], bins=20, kde=True, color=COLORS["teal"], edgecolor="white", ax=ax1)
    ax1.axvline(mean, color=COLORS["red"], ls="--", lw=1.8)
    ax1.text(mean + 0.7, ax1.get_ylim()[1] * 0.9, f"Mean GBP {mean:.2f}", color=COLORS["red"], fontweight="bold", fontsize=9)
    style(ax1, "Price distribution", "Price (GBP)", "Books")

    ax2 = fig.add_subplot(gs[1, 2])
    _, _, auto_t = ax2.pie(rating_counts.values, labels=[f"{i}*" for i in rating_counts.index], colors=PALETTE,
                           autopct="%1.0f%%", startangle=90, pctdistance=0.76, textprops={"fontsize": 9, "fontweight": "bold"},
                           wedgeprops=dict(width=0.42, edgecolor="white", linewidth=2))
    for t in auto_t:
        t.set_color("white")
    ax2.text(0, 0.04, f"{df['rating'].mean():.2f}", ha="center", va="center", fontsize=20, fontweight="bold", color=COLORS["navy"])
    ax2.text(0, -0.16, "avg stars", ha="center", va="center", fontsize=9, color="#666666")
    ax2.set_title("Rating mix", pad=10)

    # Row 2: category price | scatter | rating box
    ax3 = fig.add_subplot(gs[2, 0])
    cp2 = cat_price.head(8).iloc[::-1]
    ax3.barh(cp2.index, cp2["mean"], color=COLORS["navy"])
    ax3.barh(cp2.index[-1:], cp2["mean"].iloc[-1:], color=COLORS["orange"])
    for i, (v, n) in enumerate(zip(cp2["mean"], cp2["count"])):
        ax3.text(v + 0.7, i, f"{v:.0f}", va="center", fontsize=8)
    ax3.axvline(mean, color=COLORS["red"], ls="--", lw=1.4)
    ax3.set_xlim(0, cp2["mean"].max() * 1.25)
    style(ax3, "Average price: top 8 categories", "GBP")
    ax3.tick_params(axis="y", labelsize=8.5)

    ax4 = fig.add_subplot(gs[2, 1])
    sns.scatterplot(data=df, x="stock_count", y="price_gbp", hue="rating", palette=PALETTE,
                    s=40, alpha=0.8, legend=False, edgecolor="white", linewidth=0.4, ax=ax4)
    ax4.set_xticks(range(15, 23))
    ax4.tick_params(axis="x", labelsize=8.5)
    style(ax4, "Price vs stock (colour = stars)", "Copies in stock", "Price (GBP)")

    ax5 = fig.add_subplot(gs[2, 2])
    sns.boxplot(data=df, x="rating", y="price_gbp", hue="rating", palette=PALETTE, legend=False,
                width=0.6, fliersize=0, ax=ax5)
    style(ax5, "Price by rating", "Stars", "Price (GBP)")

    fig.text(0.06, 0.018, "Source: books.toscrape.com (public scraping practice site). Scraped with Python (requests + BeautifulSoup), "
             "analysed with pandas/scipy, visualised with matplotlib/seaborn.", fontsize=9, color="#667085", va="bottom")
    fig.savefig(FIG_DIR / "dashboard.png", dpi=170, facecolor=BG)
    plt.close(fig)
    print("  chart saved: dashboard.png")
    print("\nVisualization finished. Outputs in:", FIG_DIR)


if __name__ == "__main__":
    main()
