# How the grant data was collected (December 22, 2026)

**Source:** IMLS Awarded Grants search, https://www.imls.gov/grants/awarded-grants

## Step 1. Search listings
Ten quoted full-text searches, every results page read:

| Phrase | Results |
|---|---|
| "artificial intelligence" | 71 |
| "machine learning" | 10 |
| "generative AI" | 4 |
| "large language model" | 4 |
| "natural language processing" | 5 |
| "chatbot" | 2 |
| "neural network" | 1 |
| "computer vision" | 0 |
| "AI literacy" | 17 |
| "deep learning" | 4 |

118 rows, 95 unique grants (72 Office of Library Services, 22 Office of Museum Services, 1 Other Initiatives).
All rows are in `search_listing_rows.psv` (phrase | page | log number | institution | fiscal year | program | federal funds | funding office | city | state).

## Step 2. Project descriptions
Each grant page was opened and the project description was copied **verbatim**, including the site's own typos.
The build environment's network could not reach imls.gov directly, so pages were read in a cloud web browser and the text was copied from the page.
`scripts/harvest_imls.py` repeats both steps with `requests` for anyone with direct access; it has not been run against the live site.

- 87 descriptions copied (`description_status = verbatim_browser`).
- 8 FY2025 grant pages returned "Page not found" on December 22, 2026 (`description_status = failed`):
  MG-259281-OMS-25, MG-259280-OMS-25, RE-259040-OLS-25, RE-259041-OLS-25, LG-259132-OLS-25, LG-259108-OLS-25, RE-258987-OLS-25, ALHC-258024-OMS-25.
  FY2025 is therefore missing from the analysis.
- LG-248930-OLS-21 (a) is an FY2025 amendment row; its page has four paragraphs (three are amendment lines).
- The page for LG-71-17-0124-17 is listed under the University of Maryland but its description names Kent State; it was kept as published.

## Step 3. Screening (in `scripts/topic_model.py`)
Full-text search also matches loosely (for example "AI literacy" returns plain literacy programs).
A grant is kept only if its own description contains an AI term (artificial intelligence, AI, machine learning, generative, large language model / LLM, natural language processing / NLP, chatbot, neural network, deep learning, computer vision, algorithm).
Result: 79 grants kept, 8 excluded.

## Rights
Grant listings and descriptions are published by IMLS, a U.S. federal agency. They are shared here for research, with links back to each grant page.
