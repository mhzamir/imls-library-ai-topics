# Figures and network graphs for the IMLS AI grants study

Ten more figures for the study of 79 IMLS grants whose abstracts mention AI: five charts of themes and funding, and five network graphs. Each figure is saved as a 300 dpi PNG and an editable SVG in `figures/`. Network metrics and the data behind each chart are in `tables/`. All paths below are relative to this `visualizations/` folder.

## How to rebuild

From the repository root:

```bash
pip install -r requirements.txt
python visualizations/scripts/make_figures.py
```

The script re-fits the repo's TF-IDF + NMF model (k = 5, seed 0) and stops if it does not reproduce the published topic assignments in `results/grant_topic_assignments.csv` (it reproduces all 79).

**Renaming themes:** edit `theme_labels.json` and re-run. The names there are the five proposed names from the article draft and are not yet confirmed.

**Partner coding:** `data/partners_coded.csv` lists the outside organizations named in each abstract, hand-coded from the abstract text (61 ties across 32 grants). Units of the lead's own organization (for example UNT Libraries in a UNT grant) are not counted, and unnamed partners ("and partners", "five public libraries") are not counted. It is an interpretation of the published abstracts, not data supplied by IMLS.

## Figure list and draft captions

**Figure 1. `01_theme_by_year_heatmap`.** Number of AI grants in each theme by fiscal year, FY2007 to FY2026. Years with no AI grants are omitted. FY2025 is marked n/a because its eight grant pages returned "Page not found" at collection. Darker cells mean more grants. FY2026 holds 45 of the 79 grants, and the three newer themes (public and civic, AI literacy, workforce skills) appear almost only from FY2020 on.

![Figure 1](figures/01_theme_by_year_heatmap.png)

**Figure 2. `02_theme_by_period_grants_and_funds`.** Grants (left) and federal funds (right) per theme in three fiscal periods. No public and civic, AI literacy or workforce skills grants were awarded before FY2020; together they took $5.2M in FY2025-26.

![Figure 2](figures/02_theme_by_period_grants_and_funds.png)

**Figure 3. `03_award_sizes_by_theme`.** Federal funds per grant by theme. Each dot is one grant and the bar marks the theme median. Research data and web archive grants have the largest median award ($319K) and the widest spread.

![Figure 3](figures/03_award_sizes_by_theme.png)

**Figure 4. `04_program_by_theme_heatmap`.** Grants per IMLS program and theme. National Leadership Grants for Libraries (42) and the Laura Bush 21st Century Librarian program (20) fund most AI work; Laura Bush grants are spread across all five themes. The two Native American library programs are combined.

![Figure 4](figures/04_program_by_theme_heatmap.png)

**Figure 5. `05_funds_by_state`.** Federal funds by state of the lead institution, with grant counts in parentheses. Virginia, Texas and Indiana lead, at $2.9M to $3.5M each.

![Figure 5](figures/05_funds_by_state.png)

**Figure 6. `06_network_theme_terms`.** Theme-term network. Each theme node links to its 10 highest-weight terms in the NMF model; line width shows the term's weight. Six terms are shared by two themes (in bold): archives, metadata and team link the collections and research data themes; librarians links research data and AI literacy; staff links AI literacy and workforce skills; development links collections and workforce skills.

![Figure 6](figures/06_network_theme_terms.png)

**Figure 7. `07_network_grant_theme_bipartite`.** Grant-theme network. Each grant links to every theme that carries at least 20% of its topic weight. Grey grants sit in one theme; blue grants (40 of 79) bridge two or more and are placed between their themes, weighted by share. The most common bridges are research data with public and civic (9 grants) and collections with research data or with public and civic (8 each). See `tables/theme_overlap_bridging_grants.csv`.

![Figure 7](figures/07_network_grant_theme_bipartite.png)

**Figure 8. `08_network_grant_similarity`.** Grant similarity network. Each grant links to the three grants with the most similar abstracts (cosine similarity of TF-IDF vectors; 79 nodes, 164 links, one component). The layout is the same in every panel; each panel colors one theme. 62% of links join grants in the same theme (theme assortativity 0.50; modularity of the five themes 0.43). Louvain community detection finds 8 communities (modularity 0.64) that only partly match the themes (NMI 0.46). The workforce skills grants are the most scattered: only 17% of their links stay inside the theme, against 39% to 59% for the others.

![Figure 8](figures/08_network_grant_similarity.png)

**Figure 9. `09_network_term_cooccurrence`.** Term co-occurrence network of the 65 most frequent terms (55 single words and 10 two-word terms). Terms are linked when they appear together in at least 3 abstracts more often than chance (normalized PMI above 0.1; 525 links). Each panel highlights the terms whose NMF weight is highest in that theme. The most central bridging terms by betweenness are enhance, training, knowledge, education, team and technologies.

![Figure 9](figures/09_network_term_cooccurrence.png)

**Figure 10. `10_network_collaboration`.** Collaboration network of lead institutions and the outside partners named in their abstracts. 32 of 79 grants name at least one outside partner, giving 103 organizations and 61 ties in 16 connected groups; 26 lead institutions name no partner and are not shown. Circles (bold names) led an AI grant; squares are partners only. The largest group (15 organizations) joins American University, the University of Illinois Urbana-Champaign, Stanford, Tennessee and UT Austin. Old Dominion University and the University of Illinois Urbana-Champaign are the most often named partners (3 grants each). Degree and betweenness are in `tables/collaboration_nodes.csv`.

![Figure 10](figures/10_network_collaboration.png)

## Tables

| File | Contents |
|---|---|
| `network_metrics.json` | All network statistics quoted above |
| `theme_by_year_counts.csv`, `theme_by_period.csv`, `program_by_theme_counts.csv`, `funds_by_state.csv` | Data behind Figures 1, 2, 4 and 5 |
| `theme_overlap_bridging_grants.csv`, `bridging_grants.csv` | Theme pairs shared by bridging grants, and the 40 bridging grants |
| `grant_similarity_nodes.csv` | Per grant: degree, betweenness, Louvain community |
| `term_cooccurrence_nodes.csv`, `term_cooccurrence_edges.csv` | Per term: frequency, dominant theme, centrality; per link: co-occurrence count and NPMI |
| `collaboration_nodes.csv`, `collaboration_edges.csv` | Per organization: type, grants led, ties, betweenness; per tie: shared grants |

## Notes for the article

- Colors follow the repo's existing figures (theme 0 blue, 1 orange, 2 aqua, 3 yellow, 4 magenta). Five hues cannot all be told apart side by side by colorblind readers, so every network shows one theme per panel or uses labels and shapes, never color alone.
- Theme names are the proposed names for the article and replace the earlier draft labels in `data/topic_labels.json` for these figures only; the topic numbers are the same.
- Network figures are dense at journal column width. Use them full page width, or use the SVG to enlarge or move labels.
- The 20% threshold in Figure 7, k = 3 in Figure 8 and the NPMI cutoff in Figure 9 are analysis choices; they are set at the top of each section in the script.
