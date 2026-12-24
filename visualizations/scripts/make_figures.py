"""Figures and network graphs for the IMLS AI grants study.

Usage (from the repository root):
    python visualizations/scripts/make_figures.py

Reads the repo's data/grants_raw.jsonl and results/grant_topic_assignments.csv,
re-fits the same TF-IDF + NMF model as scripts/topic_model.py (k = 5, seed 0) to get
term and grant weights, and checks that it reproduces the published topic assignments.

Also reads, from this folder:
    theme_labels.json          theme names (edit to rename every figure)
    data/partners_coded.csv    partner organizations named in each abstract (hand-coded)

Writes figures/*.png (300 dpi) and figures/*.svg, and tables/*.csv|json with network metrics.
"""
from __future__ import annotations

import argparse
import json
import re
import textwrap
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.pairwise import cosine_similarity

HERE = Path(__file__).resolve().parents[1]
FIG, TAB = HERE / "figures", HERE / "tables"
SEED = 0

# ---- same settings as the repo's scripts/topic_model.py ------------------------------------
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

# ---- palette (reference palette, light mode) -----------------------------------------------
THEME_COLOR = {0: "#257de0", 1: "#f47230", 2: "#00b894", 3: "#f2a600", 4: "#ee7fac"}
ORG_COLOR = {"University or college": "#257de0", "Library, archive or museum": "#f47230",
             "Other organization": "#00b894"}
INK, INK2, GRID, AXIS, FAINT = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#d9d9d9"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlecolor": INK,
    "axes.titlelocation": "left", "svg.fonttype": "none", "savefig.bbox": "tight",
    "savefig.facecolor": "white", "text.parse_math": False,
})

# lead institutions as recorded by IMLS -> parent organization
LEAD_FIX = {
    "Carnegie Mellon University Libraries": "Carnegie Mellon University",
    "Georgia Tech Library": "Georgia Institute of Technology",
    "North Carolina State University Libraries": "NC State University",
    "University Galleries at NCAT": "North Carolina A&T State University",
    "University of Illinois": "University of Illinois Urbana-Champaign",
    "University of Maryland, School of Information": "University of Maryland, College Park",
    "University of Maryland, Baltimore Campus": "University of Maryland, Baltimore",
    "University of Nebraska": "University of Nebraska-Lincoln",
    "The University of Tennessee": "University of Tennessee, Knoxville",
    "University at Albany": "University at Albany, SUNY",
    "Virginia Polytechnic Institute": "Virginia Tech",
    "Virginia Polytechnic Institute and State University Libraries": "Virginia Tech",
    "Virginia Tech University Libraries": "Virginia Tech",
    "Purdue University Libraries and School of Information Studies": "Purdue University",
    "Indiana University, Luddy School of Informatics, Computing, and Engineering": "Indiana University",
    "Indiana University, School of Library and Information Science": "Indiana University",
    "University of North Texas College of Information": "University of North Texas",
    "University of North Texas, College of Information": "University of North Texas",
    "Drexel University, College of Computing and Informatics": "Drexel University",
    "George Mason University": "George Mason University (VIVA)",
    "COBIMET": "COBIMET (Puerto Rico)",
    "Museum of New Mexico Foundation": "Museum of Indian Arts and Culture",
    "SAMSAT: San Antonio Museum of Science and Technology": "San Antonio Museum of Science and Technology",
    "University of Texas at Austin": "University of Texas at Austin",
}
UNIV = re.compile(r"Universit|College|Institute of Technology|Tech\b|SUNY", re.I)
LAM = re.compile(r"Librar|Museum|Archive|Galler|Garden|Aquarium|Exploratorium|MESS Hall|"
                 r"Historical Society|Computer History|Black Archives|Indian Arts", re.I)


def lead_name(raw: str) -> str:
    base = re.sub(r"\s*\(.*\)\s*$", "", raw).strip()
    if raw.startswith("Museum of New Mexico Foundation"):
        return "Museum of Indian Arts and Culture"
    if raw.startswith("George Mason"):
        return "George Mason University (VIVA)"
    return LEAD_FIX.get(base, base)


def org_type(name: str) -> str:
    if name in {"Museum of Indian Arts and Culture", "Columbus Metropolitan Library",
                "Memphis Public Libraries", "New Jersey State Library", "Pottsboro Area Public Library",
                "COBIMET (Puerto Rico)"}:
        return "Library, archive or museum"
    if name in {"George Mason University (VIVA)"}:
        return "University or college"
    if name in {"Association of Research Libraries", "WGBH Educational Foundation",
                "Southwest Center for Educational Excellence", "Ak-Chin Indian Community",
                "Wyandotte Nation"}:
        return "Other organization"
    if UNIV.search(name) and "Galler" not in name:
        return "University or college"
    if LAM.search(name):
        return "Library, archive or museum"
    return "Other organization"


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.png", dpi=300)
    fig.savefig(FIG / f"{name}.svg")
    plt.close(fig)


def wrap(s: str, n: int) -> str:
    return "\n".join(textwrap.wrap(s, n))


def source_note(fig, text: str, y: float = -0.02) -> None:
    fig.text(0.01, y, text, fontsize=7, color=INK2, ha="left", va="top")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=HERE.parent,
                    help="repository root (default: the parent of visualizations/)")
    repo = ap.parse_args().repo
    FIG.mkdir(exist_ok=True)
    TAB.mkdir(exist_ok=True)

    labels = json.loads((HERE / "theme_labels.json").read_text())
    LONG = {int(k): v["label"] for k, v in labels.items() if k.isdigit()}
    SHORT = {int(k): v["short"] for k, v in labels.items() if k.isdigit()}

    # ---- data and model -----------------------------------------------------------------------
    raw = pd.read_json(repo / "data" / "grants_raw.jsonl", lines=True)
    desc = raw["description"].fillna("")
    df = raw[(desc.str.len() > 0) & desc.str.contains(AI_TERMS)].reset_index(drop=True)
    df["funds"] = df["federal_funds"].str.replace(r"[$,]", "", regex=True).astype(float)
    pub = pd.read_csv(repo / "results" / "grant_topic_assignments.csv")

    tfidf = TfidfVectorizer(stop_words=STOP, ngram_range=(1, 2), min_df=2, max_df=0.6,
                            token_pattern=TOKEN)
    X = tfidf.fit_transform(df["description"])
    terms = np.array(tfidf.get_feature_names_out())
    B = CountVectorizer(vocabulary=tfidf.vocabulary_, binary=True, ngram_range=(1, 2),
                        token_pattern=TOKEN, stop_words=STOP).fit_transform(df["description"]).toarray()
    nmf = NMF(5, init="nndsvda", random_state=SEED, max_iter=2000)
    W = nmf.fit_transform(X)
    H = nmf.components_
    df["topic"] = W.argmax(1)
    share = W / W.sum(1, keepdims=True).clip(min=1e-12)
    chk = df[["log_number", "topic"]].merge(pub[["log_number", "topic"]], on="log_number",
                                           suffixes=("", "_pub"))
    agree = float((chk["topic"] == chk["topic_pub"]).mean())
    assert len(chk) == 79 and agree == 1.0, f"model does not reproduce published topics ({agree:.2%})"
    df["lead"] = df["institution"].map(lead_name)
    df["lead_type"] = df["lead"].map(org_type)
    df["period"] = np.where(df["fiscal_year"] >= 2025, "FY2025-26",
                            np.where(df["fiscal_year"] >= 2020, "FY2020-24", "FY2007-19"))
    order = df["topic"].value_counts().index.tolist()  # largest theme first
    metrics: dict = {"model_reproduces_published_assignments": agree, "grants": int(len(df))}

    # ==== Figure 1: grants per theme by fiscal year (heatmap) ===================================
    years = list(range(2007, 2027))
    ct = pd.crosstab(df["topic"], df["fiscal_year"]).reindex(index=order, columns=years, fill_value=0)
    keep = [y for y in years if ct[y].sum() > 0 or y == 2025]
    ct = ct[keep]
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    vals = ct.to_numpy().astype(float)
    ax.imshow(vals, cmap=BLUES, vmin=0, vmax=vals.max(), aspect="auto")
    for i in range(vals.shape[0]):
        for j, y in enumerate(keep):
            v = int(vals[i, j])
            if y == 2025:
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=7, color=INK2)
            elif v:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                        color="white" if v >= 8 else INK)
    ax.set_xticks(range(len(keep)), [f"FY{str(y)[2:]}" for y in keep])
    ax.set_yticks(range(len(order)), [wrap(f"{LONG[t]} (n={ct.loc[t].sum()})", 40) for t in order])
    ax.set_xticks(np.arange(-.5, len(keep)), minor=True)
    ax.set_yticks(np.arange(-.5, len(order)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("AI grants per theme and fiscal year")
    source_note(fig, "Years with no AI grants are omitted. FY2025 (n/a): 8 grant pages returned "
                     "'Page not found' at collection. Source: IMLS awarded-grants database.")
    save(fig, "01_theme_by_year_heatmap")
    ct.to_csv(TAB / "theme_by_year_counts.csv")

    # ==== Figure 2: grants and funds per theme by period (two heatmaps) ==========================
    per = ["FY2007-19", "FY2020-24", "FY2025-26"]
    cnt = pd.crosstab(df["topic"], df["period"]).reindex(index=order, columns=per, fill_value=0)
    usd = (df.pivot_table(index="topic", columns="period", values="funds", aggfunc="sum")
           .reindex(index=order, columns=per).fillna(0) / 1e6)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, mat, fmt, ttl in [(axes[0], cnt, "{:.0f}", "Grants"),
                              (axes[1], usd, "${:.1f}M", "Federal funds")]:
        fmt0 = "0" if ttl == "Grants" else "$0"
        v = mat.to_numpy().astype(float)
        ax.imshow(v, cmap=BLUES, vmin=0, vmax=v.max(), aspect="auto")
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                ax.text(j, i, fmt.format(v[i, j]) if v[i, j] else fmt0, ha="center", va="center", fontsize=8,
                        color="white" if v[i, j] > 0.6 * v.max() else INK)
        n = df["period"].value_counts()
        ax.set_xticks(range(3), [f"{p}\n(n={n.get(p, 0)})" for p in per])
        ax.set_xticks(np.arange(-.5, 3), minor=True)
        ax.set_yticks(np.arange(-.5, len(order)), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(ttl, fontsize=10)
    axes[0].set_yticks(range(len(order)), [wrap(LONG[t], 36) for t in order])
    fig.suptitle("Grants and federal funds per theme, by fiscal period", x=0.01, ha="left",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    source_note(fig, "FY2025 is missing from the data (8 grant pages not found).")
    save(fig, "02_theme_by_period_grants_and_funds")
    pd.concat({"grants": cnt, "funds_usd_millions": usd.round(3)}, axis=1).to_csv(TAB / "theme_by_period.csv")

    # ==== Figure 3: award sizes per theme (strip plot) ============================================
    fig, ax = plt.subplots(figsize=(9, 3.6))
    rng = np.random.default_rng(SEED)
    ypos = {t: i for i, t in enumerate(order[::-1])}
    for t in order:
        v = df.loc[df["topic"] == t, "funds"] / 1000
        y = ypos[t] + rng.uniform(-0.18, 0.18, len(v))
        ax.scatter(v, y, s=34, color="#257de0", edgecolors="white", linewidths=1, zorder=3)
        med = v.median()
        ax.plot([med, med], [ypos[t] - 0.32, ypos[t] + 0.32], color=INK, linewidth=2, zorder=4)
        ax.text(815, ypos[t], f"${v.sum() / 1000:.1f}M total, median ${med:,.0f}K",
                va="center", fontsize=8, color=INK)
    ax.set_yticks(list(ypos.values()), [wrap(f"{LONG[t]} (n={(df['topic'] == t).sum()})", 38)
                                        for t in ypos])
    ax.set_xlim(0, 800)
    ax.set_xlabel("Federal funds per grant ($ thousands)")
    ax.grid(axis="x", visible=True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Award sizes per theme (each dot is one grant; bar marks the median)")
    save(fig, "03_award_sizes_by_theme")

    # ==== Figure 4: grant program by theme (heatmap) ==============================================
    prog = df["program"].replace({
        "Museums Empowered: Professional Development Opportunities for Museum Staff": "Museums Empowered",
        "Museum Grants for African American History and Culture": "African American History and Culture",
        "Native American Library Services: Enhancement Grants": "Native American Library Services",
        "Native American Enhancement Grants": "Native American Library Services",
        "Inspire! Grants for Small Museums": "Inspire! Grants for Small Museums",
    })
    pt = pd.crosstab(prog, df["topic"]).reindex(columns=order, fill_value=0)
    pt = pt.loc[pt.sum(1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    v = pt.to_numpy().astype(float)
    ax.imshow(v, cmap=BLUES, vmin=0, vmax=v.max(), aspect="auto")
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            if v[i, j]:
                ax.text(j, i, f"{int(v[i, j])}", ha="center", va="center", fontsize=8,
                        color="white" if v[i, j] > 0.6 * v.max() else INK)
    ax.set_xticks(range(len(order)), [wrap(SHORT[t], 12) for t in order])
    ax.set_yticks(range(len(pt)), [f"{p} (n={pt.loc[p].sum()})" for p in pt.index])
    ax.set_xticks(np.arange(-.5, len(order)), minor=True)
    ax.set_yticks(np.arange(-.5, len(pt)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Grants per IMLS program and theme", pad=34)
    source_note(fig, "The two Native American library programs are combined.")
    save(fig, "04_program_by_theme_heatmap")
    pt.to_csv(TAB / "program_by_theme_counts.csv")

    # ==== Figure 5: funds by state (bars) =========================================================
    st = df.groupby("state").agg(grants=("log_number", "size"), funds=("funds", "sum"))
    st = st.sort_values("funds", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 7.2))
    ax.barh(st.index, st["funds"] / 1e6, color="#257de0", height=0.62)
    for i, (s, r) in enumerate(st.iterrows()):
        ax.text(r["funds"] / 1e6 + 0.04, i, f"${r['funds'] / 1e6:.2f}M ({int(r['grants'])})",
                va="center", fontsize=7.5, color=INK)
    ax.set_xlabel("Federal funds ($ millions); grants in parentheses")
    ax.set_xlim(0, st["funds"].max() / 1e6 * 1.22)
    ax.grid(axis="x", visible=True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(f"AI grant funds by state of the lead institution ({len(st)} states and territories)")
    save(fig, "05_funds_by_state")
    st.sort_values("funds", ascending=False).to_csv(TAB / "funds_by_state.csv")

    # ==== Network A: theme-term network ===========================================================
    topn = 10
    G = nx.Graph()
    for t in range(5):
        G.add_node(f"T{t}", kind="theme", topic=t)
        for i in np.argsort(-H[t])[:topn]:
            w = float(H[t, i] / H[t].max())
            G.add_node(terms[i], kind="term")
            G.add_edge(f"T{t}", terms[i], weight=w)
    shared = sorted([n for n, d in G.nodes(data=True) if d["kind"] == "term" and G.degree(n) > 1])
    ang = {t: a for t, a in zip(order, np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, 5, endpoint=False))}
    pos = {f"T{t}": np.array([np.cos(ang[t]), np.sin(ang[t])]) for t in range(5)}
    for t in range(5):
        own = [n for n in G.neighbors(f"T{t}") if n not in shared]
        own.sort(key=lambda n: -G[f"T{t}"][n]["weight"])
        spread = np.linspace(-1.4, 1.4, len(own))
        for j, (n, da) in enumerate(zip(own, spread)):
            r = 0.42 + 0.2 * (j % 2)
            pos[n] = pos[f"T{t}"] + r * np.array([np.cos(ang[t] + da), np.sin(ang[t] + da)])
    by_hubs: dict = {}
    for n in shared:
        by_hubs.setdefault(tuple(sorted(G.neighbors(n))), []).append(n)
    for hubs, ns in by_hubs.items():
        mid = 0.72 * np.mean([pos[h] for h in hubs], axis=0)
        perp = np.array([-mid[1], mid[0]]) / (np.linalg.norm(mid) + 1e-9)
        for j, n in enumerate(ns):
            pos[n] = mid + perp * 0.2 * (j - (len(ns) - 1) / 2)
    fig, ax = plt.subplots(figsize=(10, 9))
    for u, v_, d in G.edges(data=True):
        t = G.nodes[u].get("topic", G.nodes[v_].get("topic"))
        ax.plot(*zip(pos[u], pos[v_]), color=THEME_COLOR[t], alpha=0.35 + 0.5 * d["weight"],
                linewidth=0.6 + 2.4 * d["weight"], zorder=1, solid_capstyle="round")
    for n, d in G.nodes(data=True):
        x, y = pos[n]
        if d["kind"] == "theme":
            t = d["topic"]
            ax.scatter(x, y, s=900, color=THEME_COLOR[t], edgecolors="white", linewidths=2, zorder=3)
            ax.text(x, y, str(t), ha="center", va="center", color="white" if t != 3 else INK,
                    fontsize=10, fontweight="bold", zorder=4)
            ix = -0.32 * np.cos(ang[t])
            iy = -0.22 * np.sin(ang[t]) if abs(np.sin(ang[t])) > 0.6 else -0.21
            ax.text(x + ix, y + iy, wrap(f"{LONG[t]} (n={(df['topic'] == t).sum()})", 24),
                    ha="center", va="center", fontsize=8.5, fontweight="bold", color=INK, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        else:
            sh = n in shared
            ax.scatter(x, y, s=70 if sh else 40, color=INK if sh else "#9c9c9c",
                       edgecolors="white", linewidths=1.5, zorder=3)
            if sh:
                ha, va, ox, oy = "center", "bottom", 0, 0.035
            else:
                hub = pos[next(iter(G.neighbors(n)))]
                dx, dy = (np.array([x, y]) - hub) / np.linalg.norm(np.array([x, y]) - hub)
                ha = "left" if dx > 0.3 else "right" if dx < -0.3 else "center"
                va = "bottom" if dy > 0.3 else "top" if dy < -0.3 else "center"
                ox, oy = 0.03 * dx, 0.03 * dy
            ax.text(x + ox, y + oy, n, ha=ha, va=va, fontsize=7.5,
                    fontweight="bold" if sh else "normal", color=INK, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.75))
    ax.set_axis_off()
    ax.set_title(f"Theme-term network: each theme linked to its {topn} highest-weight terms")
    ax.set_aspect("equal")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#9c9c9c", label="Term in one theme"),
                       Line2D([], [], marker="o", ls="", color=INK, label="Term shared by two or more themes"),
                       Line2D([], [], color=INK2, lw=3, label="Thicker line = higher NMF weight")],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=8)
    save(fig, "06_network_theme_terms")
    metrics["theme_term_network"] = {"top_terms_per_theme": topn, "shared_terms": shared}

    # ==== Network B: grant-theme bipartite (mixed membership) =====================================
    thr = 0.2
    BG = nx.Graph()
    for t in range(5):
        BG.add_node(f"T{t}", kind="theme", topic=t)
    for i, r in df.iterrows():
        BG.add_node(r["log_number"], kind="grant", funds=r["funds"])
        for t in range(5):
            if share[i, t] >= thr:
                BG.add_edge(r["log_number"], f"T{t}", weight=float(share[i, t]))
    bridges = [n for n, d in BG.nodes(data=True) if d["kind"] == "grant" and BG.degree(n) >= 2]
    ov = pd.DataFrame(0, index=range(5), columns=range(5))
    for g in bridges:
        ts = sorted(int(x[1:]) for x in BG.neighbors(g))
        for a, b in combinations(ts, 2):
            ov.loc[a, b] += 1
            ov.loc[b, a] += 1
    pos = {f"T{t}": np.array([np.cos(ang[t]), np.sin(ang[t])]) for t in range(5)}
    jit = np.random.default_rng(SEED)
    for t in range(5):
        solo_g = [g for g in BG.neighbors(f"T{t}") if BG.degree(g) == 1]
        for j, (g, da) in enumerate(zip(solo_g, np.linspace(-1.1, 1.1, len(solo_g)))):
            r = 0.22 + 0.09 * (j % 3)
            pos[g] = pos[f"T{t}"] + r * np.array([np.cos(ang[t] + da), np.sin(ang[t] + da)])
    for g in bridges:
        w = np.array([BG[g][h]["weight"] for h in BG.neighbors(g)])
        hp = np.array([pos[h] for h in BG.neighbors(g)])
        pos[g] = (w[:, None] * hp).sum(0) / w.sum() + jit.normal(0, 0.035, 2)
    fig, ax = plt.subplots(figsize=(10, 9))
    for u, v_, d in BG.edges(data=True):
        g = u if BG.nodes[u]["kind"] == "grant" else v_
        ax.plot(*zip(pos[u], pos[v_]), color="#84b9f3" if g in bridges else FAINT,
                linewidth=0.5 + 2 * d["weight"], alpha=0.8, zorder=1)
    for n, d in BG.nodes(data=True):
        x, y = pos[n]
        if d["kind"] == "theme":
            t = d["topic"]
            ax.scatter(x, y, s=1000, color=INK, edgecolors="white", linewidths=2, zorder=3)
            ax.text(x, y, str(t), ha="center", va="center", color="white", fontsize=9,
                    fontweight="bold", zorder=4)
            lx, ly = 1.95 * np.cos(ang[t]), 1.62 * np.sin(ang[t])
            ax.text(lx, ly, wrap(f"{t}. {LONG[t]}", 24), ha="center", va="center",
                    fontsize=8.5, fontweight="bold", color=INK, zorder=5)
        else:
            s = 12 + 70 * (d["funds"] / df["funds"].max())
            ax.scatter(x, y, s=s * 1.6, color="#257de0" if n in bridges else "#9c9c9c",
                       edgecolors="white", linewidths=1, zorder=3)
    ax.set_axis_off()
    ax.set_aspect("equal")
    ax.set_xlim(-2.45, 2.45)
    ax.set_ylim(-1.75, 1.85)
    ax.set_title("Grant-theme network: grants linked to every theme carrying at least 20% of their topic weight")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#9c9c9c", label="Grant in one theme"),
                       Line2D([], [], marker="o", ls="", color="#257de0",
                              label=f"Bridging grant, two or more themes (n={len(bridges)})"),
                       Line2D([], [], marker="o", ls="", color="#9c9c9c", markersize=10,
                              label="Larger dot = larger award")],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=8)
    save(fig, "07_network_grant_theme_bipartite")
    ov.index = ov.columns = [SHORT[t] for t in range(5)]
    ov.to_csv(TAB / "theme_overlap_bridging_grants.csv")
    pd.DataFrame([{"log_number": g, "institution": df.set_index("log_number").loc[g, "institution"],
                   "themes": "; ".join(SHORT[int(x[1:])] for x in BG.neighbors(g))} for g in bridges]
                 ).to_csv(TAB / "bridging_grants.csv", index=False)
    metrics["grant_theme_network"] = {"share_threshold": thr, "bridging_grants": len(bridges),
                                      "single_theme_grants": int(len(df) - len(bridges))}

    # ==== Network C: grant similarity network, faceted by theme ===================================
    S = cosine_similarity(X)
    np.fill_diagonal(S, 0)
    k = 3
    SG = nx.Graph()
    SG.add_nodes_from(range(len(df)))
    for i in range(len(df)):
        for j in np.argsort(-S[i])[:k]:
            if S[i, j] > 0:
                SG.add_edge(i, int(j), weight=float(S[i, j]))
    theme_part = [set(np.where(df["topic"] == t)[0]) for t in range(5)]
    comms = nx.community.louvain_communities(SG, weight="weight", seed=SEED, resolution=1.0)
    lab_comm = np.zeros(len(df), int)
    for c, members in enumerate(comms):
        lab_comm[list(members)] = c
    nx.set_node_attributes(SG, df["topic"].to_dict(), "topic")
    within = sum(1 for u, v_ in SG.edges() if df.loc[u, "topic"] == df.loc[v_, "topic"])
    metrics["grant_similarity_network"] = {
        "nearest_neighbors": k, "nodes": SG.number_of_nodes(), "edges": SG.number_of_edges(),
        "components": nx.number_connected_components(SG),
        "share_of_edges_within_a_theme": round(within / SG.number_of_edges(), 3),
        "modularity_of_nmf_themes": round(nx.community.modularity(SG, theme_part, weight="weight"), 3),
        "louvain_communities": len(comms),
        "modularity_of_louvain": round(nx.community.modularity(SG, comms, weight="weight"), 3),
        "nmi_louvain_vs_themes": round(normalized_mutual_info_score(df["topic"], lab_comm), 3),
        "ari_louvain_vs_themes": round(adjusted_rand_score(df["topic"], lab_comm), 3),
        "theme_assortativity": round(nx.attribute_assortativity_coefficient(
            SG, "topic"), 3),
    }
    pos = nx.spring_layout(SG, weight="weight", seed=SEED, k=0.25, iterations=500)
    deg = dict(SG.degree())
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.6))
    axes = axes.ravel()
    for p, t in enumerate(order):
        ax = axes[p]
        for u, v_ in SG.edges():
            both = df.loc[u, "topic"] == t and df.loc[v_, "topic"] == t
            ax.plot(*zip(pos[u], pos[v_]), color=THEME_COLOR[t] if both else GRID,
                    linewidth=1.4 if both else 0.6, zorder=2 if both else 1)
        m = (df["topic"] == t).to_numpy()
        xy = np.array([pos[i] for i in range(len(df))])
        ax.scatter(xy[~m, 0], xy[~m, 1], s=14, color=FAINT, zorder=2)
        ax.scatter(xy[m, 0], xy[m, 1], s=[20 + 12 * deg[i] for i in np.where(m)[0]],
                   color=THEME_COLOR[t], edgecolors="white", linewidths=1, zorder=3)
        ax.set_title(wrap(f"{t}. {LONG[t]} (n={m.sum()})", 40), fontsize=9)
        ax.set_axis_off()
    ax = axes[5]
    ax.set_axis_off()
    g = metrics["grant_similarity_network"]
    ax.text(0, 0.95, "How to read", fontsize=9, fontweight="bold", color=INK, va="top",
            transform=ax.transAxes)
    ax.text(0, 0.82, wrap(
        f"Each dot is a grant, linked to the {k} grants whose abstracts are most similar "
        f"(cosine similarity of TF-IDF vectors). The layout is the same in every panel; each "
        f"panel colors one theme. Larger dot = more links.", 46) + "\n\n" + wrap(
        f"{g['share_of_edges_within_a_theme']:.0%} of links join grants in the same theme. "
        f"Modularity of the five themes: {g['modularity_of_nmf_themes']:.2f}. "
        f"Louvain finds {g['louvain_communities']} communities "
        f"(modularity {g['modularity_of_louvain']:.2f}; NMI with the themes "
        f"{g['nmi_louvain_vs_themes']:.2f}).", 46),
        fontsize=8, color=INK, va="top", transform=ax.transAxes)
    fig.suptitle("Grant similarity network: do abstracts in the same theme cluster together?",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, "08_network_grant_similarity")
    nodes = df[["log_number", "institution", "fiscal_year", "topic"]].copy()
    nodes["theme"] = nodes["topic"].map(SHORT)
    nodes["degree"] = [deg[i] for i in range(len(df))]
    nodes["louvain_community"] = lab_comm
    nodes["betweenness"] = pd.Series(nx.betweenness_centrality(SG)).round(4)
    nodes.sort_values("betweenness", ascending=False).to_csv(TAB / "grant_similarity_nodes.csv", index=False)

    # ==== Network D: term co-occurrence network, faceted by theme ==================================
    df_count = B.sum(0)
    uni = [i for i in np.argsort(-df_count) if " " not in terms[i]]
    big = [i for i in np.argsort(-df_count) if " " in terms[i] and df_count[i] >= 4]
    sel = sorted(set(uni[:55]) | set(big[:10]), key=lambda i: -df_count[i])
    # drop unigrams that only occur inside a selected bigram
    Bs = B[:, sel]
    co = Bs.T @ Bs
    N = len(df)
    TG = nx.Graph()
    for a, i in enumerate(sel):
        TG.add_node(terms[i], df=int(df_count[i]), theme=int(np.argmax(H[:, i])))
    for a, b in combinations(range(len(sel)), 2):
        n_ab = co[a, b]
        if n_ab < 3:
            continue
        pa, pb = co[a, a] / N, co[b, b] / N
        npmi = np.log((n_ab / N) / (pa * pb)) / -np.log(n_ab / N)
        if npmi > 0.1:
            TG.add_edge(terms[sel[a]], terms[sel[b]], weight=float(npmi), count=int(n_ab))
    TG.remove_nodes_from([n for n in list(TG) if TG.degree(n) == 0])
    tcomms = nx.community.louvain_communities(TG, weight="weight", seed=SEED)
    tbet = nx.betweenness_centrality(TG)
    tdeg = nx.degree_centrality(TG)
    tpart = [set(n for n in TG if TG.nodes[n]["theme"] == t) for t in range(5)]
    tpart = [p for p in tpart if p]
    metrics["term_cooccurrence_network"] = {
        "terms": TG.number_of_nodes(), "edges": TG.number_of_edges(),
        "edge_rule": "co-occur in >= 3 abstracts and NPMI > 0.1",
        "density": round(nx.density(TG), 3),
        "louvain_communities": len(tcomms),
        "modularity_of_louvain": round(nx.community.modularity(TG, tcomms, weight="weight"), 3),
        "modularity_of_dominant_theme": round(nx.community.modularity(TG, tpart, weight="weight"), 3),
        "top_betweenness": [n for n, _ in sorted(tbet.items(), key=lambda x: -x[1])[:10]],
    }
    pos = nx.spring_layout(TG, weight="weight", seed=SEED, k=0.42, iterations=500)
    fig, axes = plt.subplots(2, 3, figsize=(14, 9.4))
    axes = axes.ravel()
    for p, t in enumerate(order):
        ax = axes[p]
        mine = {n for n in TG if TG.nodes[n]["theme"] == t}
        for u, v_, d in TG.edges(data=True):
            hot = u in mine and v_ in mine
            ax.plot(*zip(pos[u], pos[v_]), color=THEME_COLOR[t] if hot else GRID,
                    linewidth=0.4 + 2.2 * d["weight"] if hot else 0.5, alpha=0.9, zorder=2 if hot else 1)
        for n in TG:
            x, y = pos[n]
            s = 10 + 6 * TG.nodes[n]["df"]
            if n in mine:
                ax.scatter(x, y, s=s, color=THEME_COLOR[t], edgecolors="white", linewidths=1, zorder=3)
            else:
                ax.scatter(x, y, s=10, color=FAINT, zorder=2)
        top = sorted(mine, key=lambda n: -TG.nodes[n]["df"])[:9]
        for n in top:
            x, y = pos[n]
            ax.text(x, y + 0.035, n, ha="center", va="bottom", fontsize=7, color=INK, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.8))
        ax.set_title(wrap(f"{t}. {LONG[t]} ({len(mine)} terms)", 42), fontsize=9)
        ax.set_axis_off()
    ax = axes[5]
    ax.set_axis_off()
    g = metrics["term_cooccurrence_network"]
    ax.text(0, 0.95, "How to read", fontsize=9, fontweight="bold", color=INK, va="top",
            transform=ax.transAxes)
    ax.text(0, 0.82, wrap(
        f"Each dot is one of the {g['terms']} most frequent terms. Two terms are linked when they "
        f"appear together in at least 3 abstracts more often than chance (NPMI > 0.1); thicker "
        f"= stronger. Larger dot = more abstracts. A term is colored in the panel of the theme "
        f"where its NMF weight is highest; up to 9 of the most frequent are named.", 46) + "\n\n" +
        wrap(f"Most central bridge terms (betweenness): "
             f"{', '.join(g['top_betweenness'][:6])}.", 46),
        fontsize=8, color=INK, va="top", transform=ax.transAxes)
    fig.suptitle("Term co-occurrence network, with each theme's vocabulary highlighted",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, "09_network_term_cooccurrence")
    pd.DataFrame([{"term": n, "abstracts": TG.nodes[n]["df"], "dominant_theme": SHORT[TG.nodes[n]["theme"]],
                   "degree_centrality": round(tdeg[n], 3), "betweenness": round(tbet[n], 4),
                   "louvain_community": next(c for c, m in enumerate(tcomms) if n in m)}
                  for n in TG]).sort_values("betweenness", ascending=False).to_csv(
        TAB / "term_cooccurrence_nodes.csv", index=False)
    pd.DataFrame([{"term_a": u, "term_b": v_, "abstracts_together": d["count"], "npmi": round(d["weight"], 3)}
                  for u, v_, d in TG.edges(data=True)]).sort_values("npmi", ascending=False).to_csv(
        TAB / "term_cooccurrence_edges.csv", index=False)

    # ==== Network E: collaboration network (lead institutions and named partners) =================
    partners = pd.read_csv(HERE / "data" / "partners_coded.csv")
    assert set(partners["log_number"]) <= set(df["log_number"]), "partner rows for unknown grants"
    CG = nx.Graph()
    for r in df.itertuples():
        if CG.has_node(r.lead):
            CG.nodes[r.lead]["grants_led"] += 1
        else:
            CG.add_node(r.lead, type=r.lead_type, grants_led=1)
    for r in partners.merge(df[["log_number", "lead", "topic"]], on="log_number").itertuples():
        if not CG.has_node(r.partner_org):
            CG.add_node(r.partner_org, type=r.partner_type, grants_led=0)
        if CG.has_edge(r.lead, r.partner_org):
            CG[r.lead][r.partner_org]["grants"] += 1
        else:
            CG.add_edge(r.lead, r.partner_org, grants=1)
    for n in CG:
        if n in set(df["lead"]):
            CG.nodes[n]["type"] = org_type(n)
    comps = sorted(nx.connected_components(CG), key=len, reverse=True)
    linked = CG.subgraph([n for n in CG if CG.degree(n) > 0]).copy()
    bet = nx.betweenness_centrality(linked)
    cdeg = dict(linked.degree())
    solo = [n for n in CG if CG.degree(n) == 0]
    grants_with_partner = partners["log_number"].nunique()
    metrics["collaboration_network"] = {
        "organizations": CG.number_of_nodes(), "lead_organizations": int(df["lead"].nunique()),
        "partner_only_organizations": int(CG.number_of_nodes() - df["lead"].nunique()),
        "ties": CG.number_of_edges(), "grants_naming_an_outside_partner": int(grants_with_partner),
        "organizations_with_no_named_partner": len(solo),
        "connected_groups_with_2plus_orgs": sum(1 for c in comps if len(c) > 1),
        "largest_group_size": len(comps[0]),
        "density_linked_part": round(nx.density(linked), 4),
        "top_degree": sorted(cdeg.items(), key=lambda x: -x[1])[:8],
        "top_betweenness": [(n, round(b, 3)) for n, b in sorted(bet.items(), key=lambda x: -x[1])[:8]],
        "coding_note": "Partners are organizations named in the abstract, hand-coded; units of the lead's "
                       "own organization are not counted; unnamed partners are not counted.",
    }
    groups = sorted(nx.connected_components(linked), key=lambda c: (-len(c), sorted(c)[0]))
    ncol = 4
    blocks = [(2 if len(g_) >= 6 else 1) for g_ in groups]
    occ: set = set()
    placed = []
    for sz in blocks:
        r = 0
        while True:
            spot = next((c for c in range(ncol - sz + 1)
                         if all((r + i, c + j) not in occ for i in range(sz) for j in range(sz))), None)
            if spot is not None:
                break
            r += 1
        occ |= {(r + i, spot + j) for i in range(sz) for j in range(sz)}
        placed.append((r, spot, sz))
    nrow = max(r + sz for r, _, sz in placed)
    fig = plt.figure(figsize=(16, 3.6 * nrow + 0.8))
    gs = fig.add_gridspec(nrow, ncol, hspace=0.2, wspace=0.1, top=0.95)
    slots = [gs[r:r + sz, c:c + sz] for r, c, sz in placed]

    def draw_group(ax, nodes, big: bool) -> None:
        sub = linked.subgraph(nodes)
        if len(nodes) == 2:
            p_ = {n: np.array([x, 0.0]) for n, x in zip(sorted(nodes, key=lambda n: -sub.nodes[n]["grants_led"]), [-0.5, 0.5])}
        else:
            p_ = nx.kamada_kawai_layout(sub)
        cy = float(np.mean([v[1] for v in p_.values()]))
        for u, v_, d in sub.edges(data=True):
            ax.plot(*zip(p_[u], p_[v_]), color=AXIS, linewidth=1 + 1.2 * (d["grants"] - 1), zorder=1)
        for n in sub:
            x, y = p_[n]
            d = sub.nodes[n]
            ax.scatter(x, y, s=(60 if big else 50) + 30 * cdeg[n], color=ORG_COLOR[d["type"]],
                       marker="o" if d["grants_led"] else "s", edgecolors="white", linewidths=1.5, zorder=3)
            lead_ = d["grants_led"] > 0
            above = y > cy + 0.05 and len(nodes) > 2
            dy = (0.07 if big else 0.1) * (1 if above else -1)
            ax.text(x, y + dy, wrap(n, 20), ha="center", va="bottom" if above else "top",
                    fontsize=7.4 if big else 6.8, fontweight="bold" if lead_ else "normal", color=INK,
                    zorder=5, bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.8))
        xs = np.array(list(p_.values()))
        pad = 0.35 if big else 0.55
        ax.set_xlim(xs[:, 0].min() - pad, xs[:, 0].max() + pad)
        ax.set_ylim(xs[:, 1].min() - pad - 0.12, xs[:, 1].max() + pad * 0.6)
        ax.set_axis_off()

    for (r, c, sz), sl, grp in zip(placed, slots, groups):
        ax = fig.add_subplot(sl)
        draw_group(ax, grp, sz == 2)
        if sz == 2:
            ax.set_title(f"Connected group of {len(grp)} organizations", fontsize=9)
    hands = [Line2D([], [], marker="o", ls="", color=c, markersize=8, label=t) for t, c in ORG_COLOR.items()]
    hands += [Line2D([], [], marker="o", ls="", color=INK2, markersize=8, label="Circle (bold name): led an AI grant"),
              Line2D([], [], marker="s", ls="", color=INK2, markersize=8, label="Square: named partner only"),
              Line2D([], [], color=AXIS, lw=2.5, label="Thicker line = more shared grants")]
    fig.legend(handles=hands, frameon=False, loc="upper right", ncol=3, fontsize=8, bbox_to_anchor=(0.99, 1.0))
    m = metrics["collaboration_network"]
    fig.suptitle(f"Collaboration network: lead institutions and the outside partners named in their abstracts "
                 f"({m['grants_naming_an_outside_partner']} of {len(df)} grants)",
                 x=0.01, y=1.02, ha="left", fontweight="bold", color=INK, fontsize=11)
    source_note(fig, f"Each panel is one connected group. Not shown: {len(solo)} lead institutions whose abstracts "
                     "name no outside partner. Larger marker = more ties. Partners were hand-coded from abstract "
                     "text (data/partners_coded.csv); units of the lead's own organization are not counted.", y=0.035)
    save(fig, "10_network_collaboration")
    pd.DataFrame([{"organization": n, "type": CG.nodes[n]["type"], "grants_led": CG.nodes[n]["grants_led"],
                   "ties": CG.degree(n), "betweenness": round(bet.get(n, 0.0), 4)} for n in CG]
                 ).sort_values(["ties", "betweenness"], ascending=False).to_csv(
        TAB / "collaboration_nodes.csv", index=False)
    pd.DataFrame([{"organization_a": u, "organization_b": v_, "grants": d["grants"]}
                  for u, v_, d in CG.edges(data=True)]).to_csv(TAB / "collaboration_edges.csv", index=False)

    (TAB / "network_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
