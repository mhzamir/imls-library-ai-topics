# What are libraries and museums funded to do with AI? Topic modeling of IMLS grants

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25520450.svg)](https://doi.org/10.5281/zenodo.25520450)

An NLP study of every Institute of Museum and Library Services (IMLS) grant whose public abstract mentions artificial intelligence: **79 grants worth $22.8 million, from FY2007 to FY2026.**
The abstracts were collected from the IMLS awarded-grants database, screened, and grouped into themes with a topic model, so that a library leader, funder or researcher can see at a glance where federal AI money for libraries and museums is going.

![Topics](figures/02_topic_top_terms.png)

## The question

1. How many IMLS-funded projects involve AI, and how fast is that growing?
2. What do these projects actually do with AI: build tools, teach people, study it, or train staff?
3. How has the language of these projects changed, from "machine learning" to "generative AI", "AI literacy" and "responsible use"?

## Key findings

All numbers come from `scripts/topic_model.py` and are saved in `results/`.

1. **AI grants are a recent wave.** 45 of the 79 AI grants (57%) were awarded in FY2026 and 11 in FY2024; only 11 date from before 2020. (FY2025 is missing: its 8 grant pages returned "Page not found" when the data was collected; see Limitations.)
2. **Libraries lead.** 64 grants came from the Office of Library Services and 15 from the Office of Museum Services. The median award was $245,944.
3. **Five themes** (labels are LLM drafts, see below):

| # | Theme (draft label) | Grants | Federal funds | Median award | Top terms |
|---|---|---|---|---|---|
| 0 | AI for collections access, discovery and metadata | 24 | $6.8M | $252,186 | collections, digital, archival, content, access, metadata |
| 2 | Data curation, web archives and information research | 23 | $8.3M | $318,988 | data, research, information, web, science, metadata |
| 3 | Public libraries, civic engagement and AI | 15 | $3.4M | $195,245 | public, community, civic, engagement, residents, government |
| 1 | AI literacy programs for librarians and learners | 9 | $2.5M | $245,944 | AI literacy, literacy, librarians, programs, youth, workforce |
| 4 | AI skills and professional development for staff | 8 | $1.8M | $203,501 | Puerto Rico, professional development, training, skills, staff |

   Most AI money still goes to **using AI on collections and data** (themes 0 and 2: 47 grants, $15.1M). The newer themes, **AI literacy, civic engagement and staff training** (themes 1, 3 and 4), are smaller but concentrated in FY2026: 78% of AI literacy grants and 88% of staff-training grants are from FY2026.
4. **The vocabulary shifted.** Before 2020, 54.5% of these abstracts said "machine learning" and 18.2% said "artificial intelligence" or "AI"; in the FY2025-26 group the shares are 4.4% and 97.8%. Words about **ethics, privacy, bias or responsible use** appear in none of the 11 pre-2020 abstracts, 30.4% of FY2020-24 abstracts and 37.8% of FY2025-26 abstracts.
5. **The topics are moderately stable.** Re-fitting the model with 20 random starts gives a mean adjusted Rand index of 0.73 between runs, so the large themes are robust but individual grants near a boundary can move between themes.

## Visuals

| | |
|---|---|
| ![By year](figures/01_grants_by_year.png) | ![Topic size](figures/03_topic_size_and_funding.png) |
| ![Vocabulary](figures/04_ai_vocabulary_by_period.png) | ![Award sizes](figures/06_award_sizes.png) |

![Topic map](figures/05_topic_map.png)

## Network graphs and more charts

The [`visualizations/`](visualizations/) folder adds ten figures with captions: grants and funds by theme, year, period, program and state, plus five network graphs (theme-term, grant-theme, grant similarity, term co-occurrence and the collaboration network of lead institutions and named partners). It also holds the script that rebuilds them and the network metrics. Theme names in those figures are set in `visualizations/theme_labels.json`.

| | |
|---|---|
| ![Grant-theme network](visualizations/figures/07_network_grant_theme_bipartite.png) | ![Grant similarity network](visualizations/figures/08_network_grant_similarity.png) |

## Data

| | |
|---|---|
| Source | IMLS [Awarded Grants search](https://www.imls.gov/grants/awarded-grants) and each grant's public page |
| Collected | December 22, 2026 |
| Search | 10 quoted full-text phrases ("artificial intelligence", "machine learning", "generative AI", "large language model", "natural language processing", "chatbot", "neural network", "computer vision", "AI literacy", "deep learning"): 118 result rows, 95 unique grants |
| Text | Project descriptions copied verbatim from each grant page (median 131 words) |
| Screening | 8 grant pages not found; of the remaining 87, 79 grants whose own description names an AI term are analyzed |
| Files | `data/grants_raw.jsonl` (all 95 grants, with description, status, matched searches and link), `data/search_listing_rows.psv` (every search row), `data/HARVEST_NOTES.md` (collection details), `data/topic_labels.json` (draft labels) |
| Rights | Published by IMLS, a U.S. federal agency; reused for research with a link to every grant page |

The build environment could not reach imls.gov directly, so the pages were read in a cloud web browser and the descriptions were copied from the pages. `scripts/harvest_imls.py` repeats the collection with `requests` for anyone with direct access; it follows the page structure seen during collection but has not been run against the live site.

## Methods

1. **Screening:** keep a grant only if its own description matches an AI term (regex in `topic_model.py`). This removes loose full-text matches such as plain literacy programs.
2. **Text representation:** TF-IDF on unigrams and bigrams, English stop words plus generic grant words ("project", "library", "museum", "will", ...); terms must appear in at least 2 abstracts and at most 60% of them (994 terms).
3. **Topic model:** non-negative matrix factorization (NMF). k from 3 to 9 was scored by UMass coherence of each topic's top 10 terms (`results/k_selection.csv`); k = 5 has the best coherence among k <= 8 (-0.865). k = 9 scores slightly higher (-0.840) but splits 79 abstracts into topics as small as 4 grants.
4. **Stability:** 20 random initializations, pairwise adjusted Rand index of topic assignments.
5. **Labels, with human review flagged:** topic labels were drafted by an LLM (Claude) from each topic's top terms and three most representative abstracts. They are stored separately in `data/topic_labels.json`, marked `llm_draft_needs_human_review`, and used only for display; every count and term list is produced by the model, not by the LLM. A domain expert should confirm or rename them.
6. **Vocabulary trends:** share of abstracts in each period that match each term group.

## Limitations

- **FY2025 is missing.** Eight FY2025 grant pages, including projects at the University of Oklahoma, the University of South Carolina and the Exploratorium, returned "Page not found" on December 22, 2026, so FY2025 shows zero grants.
- **Search-based sample.** Grants that use AI without these phrases in their abstract are missed, and the IMLS full-text search behaves loosely. The sample covers what IMLS abstracts say, not every IMLS project that touches AI.
- **Short texts, small corpus.** 79 abstracts of about 130 words support broad themes, not fine distinctions. Topic 4 is partly driven by two Puerto Rico grants sharing place names.
- **Awards, not outcomes.** The study describes what projects proposed, not what they delivered.
- **No neural embeddings.** BERTopic-style sentence embeddings were not used because the model download was not available in the build environment; TF-IDF with NMF is a transparent, well-established alternative for a corpus this size.

## How to run

```bash
pip install -r requirements.txt
python scripts/harvest_imls.py   # optional: re-collect data/grants_raw.jsonl from imls.gov
python scripts/topic_model.py    # screening, topic model, stability, tables, charts
python visualizations/scripts/make_figures.py   # extra charts and network graphs
jupyter notebook notebooks/walkthrough.ipynb
```

## Repository layout

```
data/        grants_raw.jsonl, search_listing_rows.psv, HARVEST_NOTES.md, topic_labels.json
scripts/     harvest_imls.py (collection), topic_model.py (analysis)
results/     summary.json, k_selection.csv, topics.csv, grant_topic_assignments.csv, ai_vocabulary_by_period.csv
figures/     charts used in this README
notebooks/   walkthrough.ipynb (runs the analysis and shows every table and chart)
visualizations/  extra charts and network graphs: figures/, tables/, scripts/make_figures.py, partner coding
```

## Inspiration and credit

Inspired by the UNDP SDG AI Lab's portfolio sensemaking work, where volunteer data scientists used topic modeling to cluster themes across UNDP's past project documents and turn an archive into a planning tool ([UN Volunteers](https://www.unv.org/story/site-un-volunteers-and-online-volunteers-join-forces-digital-transformation-accelerate-sdg)). This repository is an independent, original analysis of public IMLS data and is not affiliated with UNDP, UN Volunteers or IMLS. It complements [ai-in-us-libraries](https://github.com/mhzamir/ai-in-us-libraries), a case dataset of AI projects in U.S. libraries.

## How to cite

If you use this code, data or findings, please cite the archived release on Zenodo:

> Zamir, H. (2026). What libraries and museums are funded to do with AI: topic modeling of IMLS grant abstracts (Version v1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25520450

- **This version (v1.0.0):** [10.5281/zenodo.25520450](https://doi.org/10.5281/zenodo.25520450)
- **All versions:** [10.5281/zenodo.25520449](https://doi.org/10.5281/zenodo.25520449), which always points to the latest release.

GitHub's "Cite this repository" button reads the same details from `CITATION.cff`.

## Author

Dr. Hassan Zamir, School of Information Studies, Dominican University. See [How to cite](#how-to-cite) above. Code is MIT licensed.
