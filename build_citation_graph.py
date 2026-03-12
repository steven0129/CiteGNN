#!/usr/bin/env python3
import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from difflib import SequenceMatcher


OPENALEX_BASE = "https://api.openalex.org"


def render_progress(current, total, width=40):
    if total <= 0:
        return "[" + ("-" * width) + "] 0/0"
    ratio = current / total
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    return f"[{bar}] {current}/{total} ({ratio * 100:5.1f}%)"


def parse_bibtex_entries(text):
    entries = []
    i = 0
    n = len(text)

    while i < n:
        at = text.find("@", i)
        if at == -1:
            break

        m = re.match(r"@\s*([A-Za-z]+)\s*\{", text[at:])
        if not m:
            i = at + 1
            continue

        entry_type = m.group(1).lower()
        brace_start = at + m.end() - 1

        depth = 0
        j = brace_start
        while j < n:
            ch = text[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1

        if j >= n:
            break

        body = text[brace_start + 1 : j]
        first_comma = body.find(",")
        if first_comma == -1:
            i = j + 1
            continue

        key = body[:first_comma].strip()
        fields_text = body[first_comma + 1 :]
        fields = parse_bibtex_fields(fields_text)
        entries.append({"entry_type": entry_type, "key": key, "fields": fields})

        i = j + 1

    return entries


def parse_bibtex_fields(s):
    fields = {}
    i = 0
    n = len(s)

    while i < n:
        while i < n and s[i] in " \t\r\n,":
            i += 1
        if i >= n:
            break

        start = i
        while i < n and (s[i].isalnum() or s[i] in "_-"):
            i += 1
        name = s[start:i].strip().lower()
        if not name:
            i += 1
            continue

        while i < n and s[i].isspace():
            i += 1
        if i >= n or s[i] != "=":
            while i < n and s[i] != ",":
                i += 1
            continue

        i += 1
        while i < n and s[i].isspace():
            i += 1
        if i >= n:
            break

        if s[i] == "{":
            value, i = read_braced_value(s, i)
        elif s[i] == '"':
            value, i = read_quoted_value(s, i)
        else:
            start = i
            while i < n and s[i] not in ",\n\r":
                i += 1
            value = s[start:i].strip()

        fields[name] = clean_bibtex_value(value)

        while i < n and s[i] != ",":
            i += 1
        if i < n and s[i] == ",":
            i += 1

    return fields


def read_braced_value(s, i):
    depth = 0
    start = i
    n = len(s)
    while i < n:
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                raw = s[start + 1 : i]
                return raw, i + 1
        i += 1
    return s[start + 1 :], n


def read_quoted_value(s, i):
    i += 1
    start = i
    n = len(s)
    escaped = False
    out = []
    while i < n:
        ch = s[i]
        if escaped:
            out.append(ch)
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == '"':
            return "".join(out), i + 1
        else:
            out.append(ch)
        i += 1
    return s[start:], n


def clean_bibtex_value(v):
    v = v.replace("\n", " ").replace("\r", " ")
    v = re.sub(r"\s+", " ", v).strip()
    return v


def normalize_doi(doi):
    if not doi:
        return None
    doi = doi.strip()
    doi = doi.replace("https://doi.org/", "").replace("http://doi.org/", "")
    doi = doi.replace("doi:", "")
    return doi.strip().lower()


def normalize_title(title):
    t = title.lower()
    t = re.sub(r"[^a-z0-9]+", "", t)
    return t


def to_openalex_work_id(work_id):
    if not work_id:
        return None
    work_id = str(work_id).strip()
    if work_id.startswith("https://openalex.org/"):
        return work_id.rsplit("/", 1)[-1]
    if work_id.startswith("W"):
        return work_id
    return None


def openalex_get(path, params=None, retries=3, sleep_sec=1.0):
    query = ""
    if params:
        query = "?" + urllib.parse.urlencode(params)
    url = f"{OPENALEX_BASE}{path}{query}"

    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": "CiteGNN/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(sleep_sec * attempt)
                continue
            return None
        except Exception:
            if attempt < retries:
                time.sleep(sleep_sec * attempt)
                continue
            return None
    return None


def resolve_work(entry):
    fields = entry["fields"]
    title = fields.get("title", "").strip()
    doi = normalize_doi(fields.get("doi"))

    if doi:
        encoded = urllib.parse.quote(f"https://doi.org/{doi}", safe="")
        data = openalex_get(f"/works/{encoded}")
        if data and data.get("id"):
            return data

    if title:
        data = openalex_get("/works", {"search": title, "per-page": 10})
        if not data or "results" not in data:
            return None

        target = normalize_title(title)
        best = None
        best_score = 0.0
        for w in data["results"]:
            candidate = normalize_title(w.get("display_name", ""))
            if not candidate:
                continue
            score = SequenceMatcher(a=target, b=candidate).ratio()
            if score > best_score:
                best_score = score
                best = w

        if best and best_score >= 0.7:
            return best

    return None


def graph_from_bib(bib_path):
    with open(bib_path, "r", encoding="utf-8") as f:
        text = f.read()

    entries = parse_bibtex_entries(text)

    nodes = {}
    edges = []
    unresolved = []
    bib_to_openalex = {}

    total = len(entries)
    for idx, e in enumerate(entries, start=1):
        print("\r" + render_progress(idx - 1, total), end="", flush=True)
        work = resolve_work(e)
        if not work:
            unresolved.append(
                {
                    "bib_key": e["key"],
                    "title": e["fields"].get("title"),
                    "doi": e["fields"].get("doi"),
                }
            )
            continue

        wid = work.get("id")
        if not wid:
            continue

        bib_to_openalex[e["key"]] = wid
        nodes[wid] = {
            "id": wid,
            "title": work.get("display_name"),
            "doi": work.get("doi"),
            "year": work.get("publication_year"),
            "cited_by_count": work.get("cited_by_count"),
            "is_seed": True,
            "bib_key": e["key"],
        }

        for ref in work.get("referenced_works", []) or []:
            edges.append({"source": wid, "target": ref, "type": "cites"})
            if ref not in nodes:
                nodes[ref] = {"id": ref, "is_seed": False}

        print("\r" + render_progress(idx, total), end="", flush=True)

    if total > 0:
        print()

    seed_ids = {nid for nid, meta in nodes.items() if meta.get("is_seed")}
    internal_edges = [
        e for e in edges if e["source"] in seed_ids and e["target"] in seed_ids
    ]

    missing_meta_ids = [
        nid
        for nid, meta in nodes.items()
        if meta.get("year") is None or meta.get("cited_by_count") is None
    ]
    total_missing = len(missing_meta_ids)
    for idx, nid in enumerate(missing_meta_ids, start=1):
        print("\r" + render_progress(idx - 1, total_missing), end="", flush=True)
        short_id = to_openalex_work_id(nid)
        if not short_id:
            continue
        work = openalex_get(f"/works/{short_id}")
        if not work:
            continue

        node = nodes.get(nid, {"id": nid})
        node["title"] = node.get("title") or work.get("display_name")
        node["doi"] = node.get("doi") or work.get("doi")
        node["year"] = work.get("publication_year")
        node["cited_by_count"] = work.get("cited_by_count")
        nodes[nid] = node
        print("\r" + render_progress(idx, total_missing), end="", flush=True)

    if total_missing > 0:
        print()

    return {
        "meta": {
            "source_bib": bib_path,
            "seed_entries": len(entries),
            "resolved_seed_works": len(bib_to_openalex),
            "unresolved_seed_works": len(unresolved),
            "generated_at_unix": int(time.time()),
        },
        "nodes": list(nodes.values()),
        "edges": edges,
        "internal_edges": internal_edges,
        "unresolved": unresolved,
        "bib_to_openalex": bib_to_openalex,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Build citation graph from a .bib file using OpenAlex API"
    )
    parser.add_argument("--input", default="test.bib", help="Input BibTeX file")
    parser.add_argument(
        "--output", default="citation_graph.json", help="Output graph JSON file"
    )
    args = parser.parse_args()

    graph = graph_from_bib(args.input)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(graph, f, ensure_ascii=False, indent=2)

    print(
        f"Done. Resolved {graph['meta']['resolved_seed_works']}/{graph['meta']['seed_entries']} seed entries. "
        f"Nodes={len(graph['nodes'])}, Edges={len(graph['edges'])}."
    )
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
