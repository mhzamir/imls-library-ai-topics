"""Harvest AI-related grants from the IMLS awarded-grants search.

Source: Institute of Museum and Library Services, "Awarded Grants" search
        https://www.imls.gov/grants/awarded-grants

Steps
  1. Run each quoted phrase as a full-text search and read every results page
     (log number, institution, fiscal year, program, federal funds, office, city, state).
  2. Open each grant page (https://www.imls.gov/grants/awarded/<log number>) and copy
     the project description that follows the "Log Number" heading.
  3. Write data/grants_raw.jsonl (one grant per line).

NOTE: the published dataset was collected on 2026-12-22 with the same steps, but
through a web browser, because the build environment could not reach imls.gov
directly (see data/HARVEST_NOTES.md). This script follows the page structure seen
then and has not been run against the live site; check its output before relying on it.

Usage:  python scripts/harvest_imls.py
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import requests
from bs4 import BeautifulSoup

BASE = "https://www.imls.gov"
PHRASES = ["artificial intelligence", "machine learning", "generative AI", "large language model",
           "natural language processing", "chatbot", "neural network", "computer vision",
           "AI literacy", "deep learning"]
OUT = Path(__file__).resolve().parents[1] / "data" / "grants_raw.jsonl"
HEADERS = {"User-Agent": "imls-library-ai-topics research script"}
FIELDS = ["log_number", "institution", "fiscal_year", "program", "federal_funds",
          "funding_office", "city", "state"]


def get(url: str) -> BeautifulSoup:
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    time.sleep(1)  # be polite
    return BeautifulSoup(r.text, "html.parser")


def search(phrase: str) -> list[dict]:
    rows, page = [], 0
    while True:
        soup = get(f"{BASE}/grants/awarded-grants?fulltext_search={quote(chr(34) + phrase + chr(34))}&page={page}")
        table = soup.find("table")
        body = table.find("tbody") if table else None
        found = body.find_all("tr") if body else []
        for tr in found:
            cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
            if len(cells) >= 8:
                rec = dict(zip(FIELDS, cells[:8]))
                rec["fiscal_year"] = int(rec["fiscal_year"])
                rec["url"] = BASE + tr.find("a")["href"]
                rows.append(rec)
        if not found or not soup.find("a", attrs={"title": re.compile("next", re.I)}) and \
                not soup.find("a", string=re.compile("Next", re.I)) and len(found) < 10:
            break
        page += 1
        if page > 50:
            break
    return rows


def description(url: str) -> str:
    soup = get(url)
    article = soup.find("article")
    if article is None:
        return ""
    heading = article.find(["h2", "h3"], string=re.compile(r"Log Number"))
    parts = []
    node = heading.next_sibling if heading else None
    while node is not None:
        text = node.get_text(" ", strip=True) if hasattr(node, "get_text") else str(node).strip()
        if text.startswith("Project Proposals"):
            break
        if text:
            parts.append(text)
        node = node.next_sibling
    return "\n\n".join(parts)


def main() -> None:
    grants: dict[str, dict] = {}
    for phrase in PHRASES:
        for rec in search(phrase):
            g = grants.setdefault(rec["log_number"], {**rec, "matched_queries": []})
            g["matched_queries"].append(phrase)
        print(f"{phrase!r}: {len(grants)} unique grants so far")
    with OUT.open("w") as f:
        for g in grants.values():
            try:
                g["description"] = description(g["url"])
                g["description_status"] = "verbatim_script" if g["description"] else "none_on_page"
            except requests.HTTPError:
                g["description"], g["description_status"] = None, "failed"
            g["fetched_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            f.write(json.dumps(g) + "\n")
    print(f"wrote {len(grants)} grants to {OUT}")


if __name__ == "__main__":
    main()
