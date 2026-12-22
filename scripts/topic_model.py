"""What do IMLS-funded projects do with AI? Topic modeling of awarded-grant abstracts.

Input : data/grants_raw.jsonl  (95 grants returned by 10 AI-related full-text searches of
        the IMLS awarded-grants database; descriptions copied verbatim from each grant page)
Steps :
  1. Keep grants whose description itself mentions an AI term (regex below).
  2. TF-IDF (unigrams + bigrams) -> NMF topic model; choose k by UMass coherence.
  3. Check stability across 20 random seeds (adjusted Rand index of topic assignments).
  4. Describe topics: top terms, representative grants, funding, years, offices.
  5. Draft topic labels. Labels in data/topic_labels.json were written by an LLM
     (Claude) from the top terms and representative abstracts and are marked
     "needs human review"; nothing in the pipeline depends on them.
Outputs: results/*.csv|json, figures/*.png
"""
from __future__ import annotations

import json
import re
import textwrap
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, RES = ROOT / "data", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
SEED, K_RANGE = 0, range(3, 10)

AI_TERMS = re.compile(
    r"artificial intelligence|\bA\.?I\.?\b|machine[- ]learning|generative|large language|\bLLMs?\b|"
    r"natural language processing|\bNLP\b|chatbot|neural net|deep learning|computer vision|algorithm",
    re.I)
STOP = list(ENGLISH_STOP_WORDS | {
    "project", "will", "library", "libraries", "museum", "museums", "university", "institute",
    "grant", "imls", "year", "years", "new", "use", "using", "including", "help", "support",
    "develop", "create", "provide", "based", "work", "also", "well", "across", "approximately",
    "two", "three", "one"})
TOKEN = r"(?u)\b[a-zA-Z][a-zA-Z\-]+\b"

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlecolor": INK,
    "axes.titlelocation": "left", "figure.dpi": 150, "savefig.bbox": "tight",
})


def umass(binary: np.ndarray, top: np.ndarray) -> float:
    """UMass coherence of one topic's top words (document co-occurrence)."""
    scores = [np.log(((binary[:, a] & binary[:, b]).sum() + 1) / binary[:, b].sum())
              for i, a in enumerate(top) for b in top[:i]]
    return float(np.mean(scores))


def main() -> None:
    raw = pd.read_json(DATA / "grants_raw.jsonl", lines=True)
    have_text = raw["description"].fillna("").str.len() > 0
    ai = raw["description"].fillna("").str.contains(AI_TERMS)
    df = raw[have_text & ai].reset_index(drop=True)
    df["funds"] = df["federal_funds"].str.replace(r"[$,]", "", regex=True).astype(float)
    df["words"] = df["description"].str.split().str.len()
    screening = {
        "grants_returned_by_searches": int(len(raw)),
        "pages_not_found": int((~have_text).sum()),
        "with_description": int(have_text.sum()),
        "description_mentions_ai": int(len(df)),
        "excluded_no_ai_term_in_description": int((have_text & ~ai).sum()),
    }

    tfidf = TfidfVectorizer(stop_words=STOP, ngram_range=(1, 2), min_df=2, max_df=0.6,
                            token_pattern=TOKEN)
    X = tfidf.fit_transform(df["description"])
    terms = np.array(tfidf.get_feature_names_out())
    binary = CountVectorizer(vocabulary=tfidf.vocabulary_, binary=True, ngram_range=(1, 2),
                             token_pattern=TOKEN, stop_words=STOP).fit_transform(
        df["description"]).toarray()

    # --- choose k --------------------------------------------------------------------
    sel = []
    for k in K_RANGE:
        nmf = NMF(k, init="nndsvda", random_state=SEED, max_iter=2000)
        W = nmf.fit_transform(X)
        coh = np.mean([umass(binary, np.argsort(-h)[:10]) for h in nmf.components_])
        sel.append({"k": k, "umass_coherence": round(float(coh), 3),
                    "smallest_topic": int(np.bincount(W.argmax(1), minlength=k).min())})
    sel = pd.DataFrame(sel)
    sel.to_csv(RES / "k_selection.csv", index=False)
    # rule: best coherence among k <= 8 (keeps topics large enough to read with 79 abstracts)
    K = int(sel[sel["k"] <= 8].sort_values("umass_coherence", ascending=False)["k"].iloc[0])

    nmf = NMF(K, init="nndsvda", random_state=SEED, max_iter=2000)
    W = nmf.fit_transform(X)
    H = nmf.components_
    df["topic"] = W.argmax(1)
    df["topic_weight_share"] = (W.max(1) / W.sum(1).clip(min=1e-12)).round(3)

    # --- stability over seeds -------------------------------------------------------------
    assign = []
    for s in range(20):
        m = NMF(K, init="random", random_state=s, max_iter=3000)
        assign.append(m.fit_transform(X).argmax(1))
    ari = [adjusted_rand_score(a, b) for a, b in combinations(assign, 2)]
    ari_vs_main = [adjusted_rand_score(df["topic"], a) for a in assign]

    # --- describe topics ------------------------------------------------------------------
    labels_path = DATA / "topic_labels.json"
    labels = json.loads(labels_path.read_text()) if labels_path.exists() else {}
    rows = []
    for t in range(K):
        sub = df[df["topic"] == t]
        rep = df.loc[np.argsort(-W[:, t])[:3]]
        rows.append({
            "topic": t,
            "label_llm_draft_needs_review": labels.get(str(t), {}).get("label", ""),
            "grants": len(sub),
            "federal_funds_total": int(sub["funds"].sum()),
            "median_award": int(sub["funds"].median()),
            "library_share_pct": round(100 * (sub["funding_office"] == "Office of Library Services").mean(), 1),
            "fy2026_share_pct": round(100 * (sub["fiscal_year"] == 2026).mean(), 1),
            "top_terms": ", ".join(terms[np.argsort(-H[t])[:12]]),
            "umass_coherence": round(umass(binary, np.argsort(-H[t])[:10]), 3),
            "representative_grants": " | ".join(f"{r.log_number} {r.institution}" for r in rep.itertuples()),
        })
    topics = pd.DataFrame(rows)
    topics.to_csv(RES / "topics.csv", index=False)
    out_cols = ["log_number", "institution", "fiscal_year", "program", "funding_office", "state",
                "funds", "topic", "topic_weight_share", "url"]
    df[out_cols].to_csv(RES / "grant_topic_assignments.csv", index=False)

    # AI vocabulary over time
    vocab = {"artificial intelligence / AI": r"artificial intelligence|\bA\.?I\.?\b",
             "machine learning": r"machine[- ]learning", "generative AI": r"generative",
             "large language models": r"large language|\bLLMs?\b",
             "natural language processing": r"natural language processing|\bNLP\b",
             "chatbot": r"chatbot", "AI literacy": r"\bAI literacy|artificial intelligence literacy",
             "ethics, privacy, bias or responsible use": r"ethic|responsib|privacy|\bbias"}
    df["period"] = np.where(df["fiscal_year"] >= 2025, "FY2025-26",
                            np.where(df["fiscal_year"] >= 2020, "FY2020-24", "FY2007-19"))
    vt = pd.DataFrame({name: df["description"].str.contains(p, flags=re.I) for name, p in vocab.items()})
    vt["period"] = df["period"]
    vocab_share = (vt.groupby("period").mean() * 100).round(1).T
    vocab_share["all_grants_n"] = vt.drop(columns="period").sum().astype(int)
    vocab_share.to_csv(RES / "ai_vocabulary_by_period.csv")

    summary = {
        "screening": screening, "k_chosen": K,
        "seed_stability_ari_mean_pairwise": round(float(np.mean(ari)), 3),
        "seed_stability_ari_vs_reported_model_mean": round(float(np.mean(ari_vs_main)), 3),
        "vocabulary_size": int(len(terms)),
        "grants_by_office": df["funding_office"].value_counts().to_dict(),
        "grants_by_fiscal_year": {int(k): int(v) for k, v in df["fiscal_year"].value_counts().sort_index().items()},
        "federal_funds_total": int(df["funds"].sum()),
        "median_award": int(df["funds"].median()),
        "median_description_words": int(df["words"].median()),
        "period_counts": df["period"].value_counts().to_dict(),
    }
    (RES / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(topics.drop(columns=["representative_grants"]).to_string())
    print(sel.to_string())
    for t in range(K):
        print(f"\n=== topic {t}")
        for r in df.loc[np.argsort(-W[:, t])[:4]].itertuples():
            print(f"- {r.log_number} | {r.institution} | {r.description[:260]}")

    # ---------------- figures ----------------
    name = lambda t: topics.loc[t, "label_llm_draft_needs_review"] or f"Topic {t}"
    colors = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, INK2][:K]

    # 1. grants by fiscal year and office
    yr = df.groupby(["fiscal_year", "funding_office"]).size().unstack(fill_value=0)
    yr = yr.reindex(range(int(df["fiscal_year"].min()), 2027), fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 4))
    bottom = np.zeros(len(yr))
    for col, c in zip(yr.columns, [BLUE, ORANGE]):
        ax.bar(yr.index, yr[col], bottom=bottom, color=c, width=0.7, label=col,
               edgecolor="white", linewidth=1)
        bottom += yr[col].to_numpy()
    ax.set_xticks(yr.index[::2])
    ax.set_ylabel("Grants")
    ax.set_title("IMLS grants whose abstracts mention AI, by fiscal year")
    ax.legend(frameon=False)
    ax.grid(axis="x", visible=False)
    ax.text(0.01, -0.2, "FY2025: 8 grant pages returned 'Page not found' and are missing.",
            transform=ax.transAxes, fontsize=8, color=INK2)
    fig.savefig(FIG / "01_grants_by_year.png")
    plt.close(fig)

    # 2. top terms per topic (small multiples)
    cols = 3 if K > 4 else K
    nrows = int(np.ceil(K / cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(4.3 * cols, 3.4 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for t in range(K):
        ax = axes[t]
        idx = np.argsort(-H[t])[:8][::-1]
        ax.barh(terms[idx], H[t, idx], color=colors[t], height=0.6)
        ax.set_title("\n".join(textwrap.wrap(f"{t}. {name(t)} (n={topics.loc[t, 'grants']})", 34)),
                     fontsize=9)
        ax.set_xticks([])
        ax.grid(False)
        ax.tick_params(axis="y", labelsize=8)
    for ax in axes[K:]:
        ax.axis("off")
    fig.suptitle("Topics in AI-related IMLS grant abstracts (NMF on TF-IDF; labels are LLM drafts)",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "02_topic_top_terms.png")
    plt.close(fig)

    # 3. funding and grant counts per topic (two panels)
    order = topics.sort_values("grants").index
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.6 * K + 1.6), sharey=True)
    lab = [name(t) for t in order]
    axes[0].barh(lab, topics.loc[order, "grants"], color=[colors[t] for t in order], height=0.6)
    axes[0].set_title("Grants", fontsize=10)
    axes[1].barh(lab, topics.loc[order, "federal_funds_total"] / 1e6,
                 color=[colors[t] for t in order], height=0.6)
    axes[1].set_title("Federal funds ($ millions)", fontsize=10)
    for ax, col in zip(axes, ["grants", "federal_funds_total"]):
        for yi, v in enumerate(topics.loc[order, col]):
            ax.text(v if col == "grants" else v / 1e6, yi,
                    f" {v}" if col == "grants" else f" ${v / 1e6:.1f}M", va="center", fontsize=8)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Size of each topic", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "03_topic_size_and_funding.png")
    plt.close(fig)

    # 4. AI vocabulary by period (heatmap, one hue)
    from matplotlib.colors import LinearSegmentedColormap
    blues = LinearSegmentedColormap.from_list("b", ["#f2f7fd", "#9cc3f1", BLUE, "#123f73"])
    per = ["FY2007-19", "FY2020-24", "FY2025-26"]
    v = vocab_share[[p for p in per if p in vocab_share.columns]]
    n_per = df["period"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(v.to_numpy(), cmap=blues, vmin=0, vmax=100, aspect="auto")
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            val = v.iloc[i, j]
            ax.text(j, i, f"{val:.0f}%", ha="center", va="center", fontsize=8,
                    color="white" if val > 55 else INK)
    ax.set_xticks(range(v.shape[1]), [f"{p}\n(n={n_per.get(p, 0)})" for p in v.columns])
    ax.set_yticks(range(v.shape[0]), v.index)
    ax.grid(False)
    ax.set_title("Share of abstracts using each term, by fiscal period")
    fig.savefig(FIG / "04_ai_vocabulary_by_period.png")
    plt.close(fig)

    # 5. 2-D map of abstracts (LSA), one panel per topic so each topic stands out
    xy = TruncatedSVD(2, random_state=SEED).fit_transform(X)
    fig, axes = plt.subplots(nrows, cols, figsize=(4 * cols, 3.4 * nrows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for t in range(K):
        ax = axes[t]
        ax.scatter(xy[:, 0], xy[:, 1], s=14, color=GRID)
        m = df["topic"] == t
        ax.scatter(xy[m, 0], xy[m, 1], s=40, color=colors[t], edgecolors="white", linewidths=0.8)
        ax.set_title("\n".join(textwrap.wrap(f"{t}. {name(t)}", 34)), fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[K:]:
        ax.axis("off")
    fig.suptitle("Where each topic's abstracts sit in a 2-D text map (LSA of TF-IDF)",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "05_topic_map.png")
    plt.close(fig)

    # 6. award size distribution by office
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for i, (off, c) in enumerate(zip(["Office of Library Services", "Office of Museum Services"], [BLUE, ORANGE])):
        vals = df.loc[df["funding_office"] == off, "funds"] / 1000
        jitter = np.random.default_rng(SEED).uniform(-0.15, 0.15, len(vals))
        ax.scatter(vals, i + jitter, color=c, s=40, edgecolors="white", linewidths=0.8)
        ax.plot([vals.median()] * 2, [i - 0.3, i + 0.3], color=INK, linewidth=2)
        ax.text(vals.median(), i + 0.35, f"median ${vals.median():,.0f}K", ha="center", fontsize=8)
    ax.set_yticks([0, 1], ["Library Services", "Museum Services"])
    ax.set_ylim(-0.6, 1.7)
    ax.set_xlabel("Federal funds per grant ($ thousands)")
    ax.set_title("Award sizes")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "06_award_sizes.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
