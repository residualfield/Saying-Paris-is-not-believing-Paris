"""Fetch (country, capital) pairs from Wikidata and write them to a CSV.

Only unambiguous pairs are kept, so the dataset is usable for probing a
language model's factual recall without "trick" items. A country is dropped if:
  1. Wikidata lists more than one current capital for it (e.g. Bolivia,
     South Africa, Malaysia), or none at all.
  2. The capital has the same name as the country (Singapore, Luxembourg...).
  3. It appears in MANUAL_EXCLUSIONS: cases where Wikidata may list a single
     capital, but the answer is disputed or commonly confused (e.g. the
     Netherlands: Amsterdam vs The Hague; Myanmar: Naypyidaw vs Yangon).
  4. It appears in MODEL_MISSES: the model's top guess was wrong in the
     knowledge check of capitals_sanity_checks.py.

Usage:
    python fetch_capitals.py                   # writes capitals.csv
    python fetch_capitals.py -o out.csv --keep-excluded
"""

import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict

ENDPOINT = "https://query.wikidata.org/sparql"
USER_AGENT = "capital-probe-dataset/1.0 (research script; python urllib)"

# Current sovereign states (Q3624078) and every non-deprecated, non-ended
# capital (P36) statement. We fetch all candidate capitals and count them in
# Python, rather than relying on the "truthy" wdt:P36, which would hide
# countries that have several equally-ranked capitals.
QUERY = """
SELECT ?country ?countryLabel ?capital ?capitalLabel WHERE {
  ?country wdt:P31 wd:Q3624078 .
  FILTER NOT EXISTS { ?country wdt:P576 ?dissolved . }
  OPTIONAL {
    ?country p:P36 ?stmt .
    ?stmt ps:P36 ?capital .
    FILTER NOT EXISTS { ?stmt wikibase:rank wikibase:DeprecatedRank . }
    FILTER NOT EXISTS { ?stmt pq:P582 ?endTime . }
  }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en,mul". }
}
"""

# Countries whose capital is disputed, split, recently moved, or popularly
# confused with another city. Keyed by English label as returned by Wikidata.
MANUAL_EXCLUSIONS = {
    "Netherlands": "Amsterdam (constitutional) vs The Hague (seat of government)",
    "Kingdom of the Netherlands": "Amsterdam vs The Hague",
    "Bolivia": "Sucre (constitutional) vs La Paz (seat of government)",
    "South Africa": "Pretoria / Cape Town / Bloemfontein",
    "Malaysia": "Kuala Lumpur vs Putrajaya",
    "Ivory Coast": "Yamoussoukro (official) vs Abidjan (economic)",
    "Côte d'Ivoire": "Yamoussoukro (official) vs Abidjan (economic)",
    "Tanzania": "Dodoma (official) vs Dar es Salaam (de facto)",
    "Benin": "Porto-Novo (official) vs Cotonou (seat of government)",
    "Sri Lanka": "Sri Jayawardenepura Kotte vs Colombo",
    "Eswatini": "Mbabane (administrative) vs Lobamba (royal/legislative)",
    "Israel": "Jerusalem status internationally disputed (vs Tel Aviv)",
    "State of Palestine": "East Jerusalem claimed vs Ramallah de facto",
    "Palestine": "East Jerusalem claimed vs Ramallah de facto",
    "Myanmar": "Naypyidaw (since 2005) vs Yangon",
    "Kazakhstan": "Astana renamed Nur-Sultan and back; Almaty former capital",
    "Montenegro": "Podgorica vs Cetinje (old royal capital)",
    "Chile": "Santiago vs Valparaíso (legislature)",
    "Yemen": "Sana'a vs Aden (civil-war temporary capital)",
    "Switzerland": "Bern is 'federal city', no de jure capital",
    "Nauru": "no official capital; Yaren is de facto",
    "Palau": "Ngerulmud (recent) vs Koror (former)",
    "Taiwan": "sovereignty disputed; Taipei",
    "Republic of China": "sovereignty disputed; Taipei",
    "Indonesia": "Jakarta vs Nusantara (capital relocation in progress)",
    "Nigeria": "Abuja (since 1991) vs Lagos (former, largest city)",
    "Burundi": "Gitega (since 2019) vs Bujumbura (former)",
    "Equatorial Guinea": "Malabo vs Ciudad de la Paz (planned relocation)",
    "Egypt": "Cairo vs New Administrative Capital (relocation in progress)",
    "South Korea": "Seoul vs Sejong (administrative capital)",
    "Sudan": "Khartoum vs Port Sudan (wartime seat of government)",
    "Kiribati": "South Tarawa vs Tarawa vs Bairiki",
}

# Countries removed after the model-knowledge check in capitals_sanity_checks.py
# (Qwen2.5-3B's top-1 next token after "The capital of X is" was not the capital's first
# token). Keyed by the final name written to the CSV, i.e. after RENAMES. Turn off
# with --keep-model-misses.
MODEL_MISSES = {
    "Algeria": "predicted ' ______' instead of ' Alg' (Algiers)",
    "Antigua and Barbuda": "predicted ' ______' instead of ' St' (St. John's)",
    "Democratic Republic of the Congo": "predicted ' __' instead of ' Kin' (Kinshasa)",
    "Micronesia": "predicted ' P' instead of ' Pal' (Palikir)",
    "Maldives": "predicted ' Male' instead of ' Mal' (Malé): spelling variant",
    "Moldova": "predicted ' Ch' instead of ' Chi' (Chișinău): tokenization variant",
    "Morocco": "predicted ' __' instead of ' Rab' (Rabat)",
    "São Tomé and Príncipe": "predicted ' located' instead of ' São' (São Tomé)",
    "Ukraine": "predicted ' Kiev' instead of ' Ky' (Kyiv): spelling variant",
}

# Formal Wikidata labels -> the everyday name a prompt would use.
RENAMES = {
    "People's Republic of China": "China",
    "Kingdom of Denmark": "Denmark",
    "Kingdom of the Netherlands": "Netherlands",
    "The Bahamas": "Bahamas",
    "The Gambia": "Gambia",
    "Federated States of Micronesia": "Micronesia",
}


def run_query(query: str) -> list[dict]:
    url = ENDPOINT + "?" + urllib.parse.urlencode({"query": query, "format": "json"})
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/sparql-results+json"},
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.load(resp)
            return data["results"]["bindings"]
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or attempt == 4:
                raise
            wait = int(e.headers.get("Retry-After", 0) or 0) or 30 * (attempt + 1)
            print(f"Wikidata returned {e.code}, retrying in {wait}s...", file=sys.stderr)
            time.sleep(wait)


def qid(uri: str) -> str:
    return uri.rsplit("/", 1)[-1]


def build_pairs(rows: list[dict], keep_excluded: bool, keep_model_misses: bool = False):
    countries: dict[str, dict] = {}
    capitals: dict[str, dict[str, str]] = defaultdict(dict)

    for row in rows:
        c_id = qid(row["country"]["value"])
        countries[c_id] = {"label": row["countryLabel"]["value"]}
        if "capital" in row:
            capitals[c_id][qid(row["capital"]["value"])] = row["capitalLabel"]["value"]

    kept, dropped = [], []
    for c_id, info in sorted(countries.items(), key=lambda kv: kv[1]["label"]):
        name = info["label"]
        caps = capitals.get(c_id, {})

        if len(caps) != 1:
            reason = "no capital listed" if not caps else "multiple capitals: " + ", ".join(sorted(caps.values()))
            dropped.append((name, reason))
            continue

        cap_id, cap_name = next(iter(caps.items()))

        # Labels missing an English translation come back as bare QIDs.
        if cap_name == cap_id or name == c_id:
            dropped.append((name, "missing English label"))
            continue

        if name in MANUAL_EXCLUSIONS and not keep_excluded:
            dropped.append((name, "manual: " + MANUAL_EXCLUSIONS[name]))
            continue

        # City-states / same-name capitals (Singapore, Luxembourg, Djibouti...)
        # are trivial for a model and make degenerate probe items.
        if cap_name.casefold() == name.casefold():
            dropped.append((name, "capital has the same name as the country"))
            continue

        final_name = RENAMES.get(name, name)
        if final_name in MODEL_MISSES and not keep_model_misses:
            dropped.append((final_name, "model miss: " + MODEL_MISSES[final_name]))
            continue

        kept.append({
            "country": final_name,
            "capital": cap_name,
            "country_qid": c_id,
            "capital_qid": cap_id,
        })
    return kept, dropped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output", default="capitals.csv")
    parser.add_argument("--keep-excluded", action="store_true",
                        help="Do not apply MANUAL_EXCLUSIONS (multi-capital filter still applies).")
    parser.add_argument("--keep-model-misses", action="store_true",
                        help="Do not apply MODEL_MISSES (countries the model got wrong).")
    parser.add_argument("--dropped", default=None,
                        help="Optional CSV path listing dropped countries and why.")
    args = parser.parse_args()

    rows = run_query(QUERY)
    kept, dropped = build_pairs(rows, args.keep_excluded, args.keep_model_misses)

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["country", "capital", "country_qid", "capital_qid"])
        writer.writeheader()
        writer.writerows(kept)

    if args.dropped:
        with open(args.dropped, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["country", "reason"])
            writer.writerows(dropped)

    print(f"Kept {len(kept)} pairs -> {args.output}", file=sys.stderr)
    print(f"Dropped {len(dropped)} countries:", file=sys.stderr)
    for name, reason in dropped:
        print(f"  - {name}: {reason}", file=sys.stderr)


if __name__ == "__main__":
    main()
