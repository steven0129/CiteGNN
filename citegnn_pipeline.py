#!/usr/bin/env python3
import argparse
import collections
import json
import math
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from difflib import SequenceMatcher

import numpy as np


OPENALEX_BASE = "https://api.openalex.org"


def render_progress(current, total, width=40, prefix=""):
    if total <= 0:
        return f"\r{prefix}[" + ("-" * width) + "] 0/0"
    ratio = current / total
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    return f"\r{prefix}[{bar}] {current}/{total} ({ratio * 100:5.1f}%)"


def load_graph(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("nodes", []), data.get("edges", [])


def extract_abstract_text(work, min_words=10):
    inverted = work.get("abstract_inverted_index")
    if not inverted or not isinstance(inverted, dict):
        return None

    pairs = []
    for token, positions in inverted.items():
        if not isinstance(token, str) or not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int):
                pairs.append((pos, token))

    if not pairs:
        return None

    pairs.sort(key=lambda x: x[0])
    abstract = " ".join(token for _, token in pairs).strip()
    if not abstract:
        return None

    if len(re.findall(r"\b\w+\b", abstract)) < min_words:
        return None
    return abstract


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
    t = (title or "").lower()
    return re.sub(r"[^a-z0-9]+", "", t)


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


def build_seed_works_from_bib(bib_path):
    with open(bib_path, "r", encoding="utf-8") as f:
        text = f.read()

    entries = parse_bibtex_entries(text)
    selected = []
    unresolved = []
    bib_to_openalex = {}
    seen = set()

    total = len(entries)
    for idx, entry in enumerate(entries, start=1):
        print(render_progress(idx - 1, total, prefix="Resolve bib    "), end="", flush=True)
        work = resolve_work(entry)
        if not work or not work.get("id"):
            unresolved.append(
                {
                    "bib_key": entry.get("key"),
                    "title": entry.get("fields", {}).get("title"),
                    "doi": entry.get("fields", {}).get("doi"),
                }
            )
            continue

        wid = work["id"]
        bib_to_openalex[entry.get("key")] = wid
        if wid in seen:
            continue
        seen.add(wid)
        selected.append((wid, 1.0, "bib", work))
        print(render_progress(idx, total, prefix="Resolve bib    "), end="", flush=True)

    if total > 0:
        print()

    return {
        "selected": selected,
        "entries": len(entries),
        "resolved": len(bib_to_openalex),
        "unresolved": unresolved,
        "bib_to_openalex": bib_to_openalex,
    }


def tokenize(text):
    if not text:
        return []
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_rank(query, docs, top_k=100, k1=1.5, b=0.75):
    q_terms = tokenize(query)
    if not q_terms or not docs:
        return []

    tokenized_docs = []
    doc_lens = []
    df = collections.Counter()
    for _, text, _ in docs:
        tokens = tokenize(text)
        tokenized_docs.append(tokens)
        doc_lens.append(len(tokens))
        for t in set(tokens):
            df[t] += 1

    n_docs = len(docs)
    avgdl = (sum(doc_lens) / n_docs) if n_docs > 0 else 1.0
    if avgdl <= 0:
        avgdl = 1.0

    scores = []
    for i, (work_id, _, work_obj) in enumerate(docs):
        tf = collections.Counter(tokenized_docs[i])
        dl = max(1, doc_lens[i])
        score = 0.0
        for q in q_terms:
            if q not in tf:
                continue
            dfi = df.get(q, 0)
            idf = math.log(1.0 + (n_docs - dfi + 0.5) / (dfi + 0.5))
            numer = tf[q] * (k1 + 1.0)
            denom = tf[q] + k1 * (1.0 - b + b * dl / avgdl)
            score += idf * (numer / denom)
        if score > 0.0:
            scores.append((work_id, score, work_obj))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


def fetch_candidates_for_filter(filter_query, per_page=200, max_pages=3):
    all_results = []
    for page in range(1, max_pages + 1):
        data = openalex_get(
            "/works",
            {
                "filter": filter_query,
                "per-page": per_page,
                "page": page,
            },
        )
        if not data:
            break
        results = data.get("results", [])
        if not results:
            break
        all_results.extend(results)
        if len(results) < per_page:
            break
    return all_results


def add_or_update_node_from_work(nodes, work, is_seed=False):
    wid = work.get("id")
    if not wid:
        return None

    node = nodes.get(wid, {"id": wid})
    node["title"] = node.get("title") or work.get("display_name")
    node["doi"] = node.get("doi") or work.get("doi")
    node["year"] = work.get("publication_year")
    node["cited_by_count"] = work.get("cited_by_count")
    node["is_seed"] = bool(node.get("is_seed", False) or is_seed)

    abstract = extract_abstract_text(work)
    if abstract:
        node["abstract"] = abstract

    nodes[wid] = node
    return wid


def select_seed_works_by_bm25(query, title_top_k=100, abstract_top_k=100, per_page=200, max_pages=3):
    title_candidates = fetch_candidates_for_filter(
        f"title.search:{query}",
        per_page=per_page,
        max_pages=max_pages,
    )
    abstract_candidates = fetch_candidates_for_filter(
        f"abstract.search:{query}",
        per_page=per_page,
        max_pages=max_pages,
    )

    title_docs = []
    title_seen = set()
    for w in title_candidates:
        wid = w.get("id")
        title = w.get("display_name") or ""
        if not wid or not title or wid in title_seen:
            continue
        title_seen.add(wid)
        title_docs.append((wid, title, w))

    abstract_docs = []
    abs_seen = set()
    for w in abstract_candidates:
        wid = w.get("id")
        abstract = extract_abstract_text(w)
        if not wid or not abstract or wid in abs_seen:
            continue
        abs_seen.add(wid)
        abstract_docs.append((wid, abstract, w))

    title_top = bm25_rank(query, title_docs, top_k=title_top_k)
    abstract_top = bm25_rank(query, abstract_docs, top_k=abstract_top_k)

    selected = []
    seen = set()
    for wid, score, w in title_top:
        if wid in seen:
            continue
        seen.add(wid)
        selected.append((wid, score, "title", w))
    for wid, score, w in abstract_top:
        if wid in seen:
            continue
        seen.add(wid)
        selected.append((wid, score, "abstract", w))

    return {
        "title_top": title_top,
        "abstract_top": abstract_top,
        "selected": selected,
        "title_candidate_count": len(title_docs),
        "abstract_candidate_count": len(abstract_docs),
    }


def build_citation_graph_from_query(
    query,
    bib_path="test.bib",
    top_k_each=100,
    hops=10,
    per_page=200,
    max_pages=3,
    hop_top_k=100,
):
    nodes = {}
    edges = []
    edge_seen = set()

    seed_data = build_seed_works_from_bib(bib_path)
    query_seed_data = select_seed_works_by_bm25(
        query=query,
        title_top_k=max(1, top_k_each),
        abstract_top_k=max(1, top_k_each),
        per_page=max(1, per_page),
        max_pages=max(1, max_pages),
    )

    work_cache = {}
    frontier = set()
    for wid, _score, _src, w in seed_data["selected"]:
        work_cache[wid] = w
        add_or_update_node_from_work(nodes, w, is_seed=True)
        frontier.add(wid)

    for wid, _score, _src, w in query_seed_data["selected"]:
        work_cache[wid] = w
        add_or_update_node_from_work(nodes, w, is_seed=True)
        frontier.add(wid)

    print(
        f"Seeds loaded: bib={seed_data['resolved']}/{seed_data['entries']} from {bib_path}, "
        f"query={len(query_seed_data['selected'])}"
    )

    all_seen = set(frontier)
    for hop in range(1, hops + 1):
        next_candidates = set()
        current = sorted(frontier)
        total = len(current)
        for idx, wid in enumerate(current, start=1):
            print(render_progress(idx - 1, total, prefix=f"Expand hop {hop} "), end="", flush=True)

            work = work_cache.get(wid)
            if not work:
                short_id = str(wid).split("/")[-1]
                if not short_id.startswith("W"):
                    continue
                work = openalex_get(f"/works/{short_id}")
                if not work:
                    continue
                work_cache[wid] = work

            refs = work.get("referenced_works", []) or []
            for ref in refs:
                key = (wid, ref)
                if key not in edge_seen:
                    edges.append({"source": wid, "target": ref, "type": "cites"})
                    edge_seen.add(key)

                if ref not in nodes:
                    nodes[ref] = {"id": ref, "is_seed": False}
                if ref not in all_seen:
                    next_candidates.add(ref)

            print(render_progress(idx, total, prefix=f"Expand hop {hop} "), end="", flush=True)
        if total > 0:
            print()

        candidate_docs = []
        cand_list = sorted(next_candidates)
        cand_total = len(cand_list)
        for i, nid in enumerate(cand_list, start=1):
            print(render_progress(i - 1, cand_total, prefix=f"BM25 hop {hop}   "), end="", flush=True)
            work = work_cache.get(nid)
            if not work:
                short_id = str(nid).split("/")[-1]
                if short_id.startswith("W"):
                    work = openalex_get(f"/works/{short_id}")
                    if work:
                        work_cache[nid] = work

            if work:
                add_or_update_node_from_work(nodes, work, is_seed=nodes.get(nid, {}).get("is_seed", False))
                title = work.get("display_name") or ""
                abstract = extract_abstract_text(work) or ""
                text = (title + " " + abstract).strip()
            else:
                meta = nodes.get(nid, {})
                text = ((meta.get("title") or "") + " " + (meta.get("abstract") or "")).strip()

            if text:
                candidate_docs.append((nid, text, work if work else {}))
            print(render_progress(i, cand_total, prefix=f"BM25 hop {hop}   "), end="", flush=True)
        if cand_total > 0:
            print()

        ranked_next = bm25_rank(query, candidate_docs, top_k=max(1, hop_top_k))
        if ranked_next:
            frontier = {nid for nid, _score, _w in ranked_next if nid not in all_seen}
        else:
            frontier = {nid for nid in cand_list[: max(1, hop_top_k)] if nid not in all_seen}

        all_seen.update(frontier)
        if not frontier:
            break

    missing_meta_ids = [
        nid
        for nid, meta in nodes.items()
        if meta.get("year") is None or meta.get("cited_by_count") is None
    ]
    total_missing = len(missing_meta_ids)
    for idx, nid in enumerate(missing_meta_ids, start=1):
        print(render_progress(idx - 1, total_missing, prefix="Fetch metadata"), end="", flush=True)
        short_id = str(nid).split("/")[-1]
        if not short_id.startswith("W"):
            continue
        work = work_cache.get(nid)
        if not work:
            work = openalex_get(f"/works/{short_id}")
            if not work:
                continue
            work_cache[nid] = work
        add_or_update_node_from_work(nodes, work, is_seed=nodes.get(nid, {}).get("is_seed", False))
        print(render_progress(idx, total_missing, prefix="Fetch metadata"), end="", flush=True)
    if total_missing > 0:
        print()

    seed_ids = {nid for nid, meta in nodes.items() if meta.get("is_seed")}
    internal_edges = [e for e in edges if e["source"] in seed_ids and e["target"] in seed_ids]

    return {
        "meta": {
            "query": query,
            "seed_mode": "bib_plus_query_bm25",
            "source_bib": bib_path,
            "top_k_each": top_k_each,
            "hop_top_k": hop_top_k,
            "seed_entries": len(seed_ids),
            "bib_entries": seed_data["entries"],
            "resolved_seed_works": seed_data["resolved"],
            "query_seed_works": len(query_seed_data["selected"]),
            "unresolved_seed_works": len(seed_data["unresolved"]),
            "max_hops": hops,
            "generated_at_unix": int(time.time()),
        },
        "nodes": list(nodes.values()),
        "edges": edges,
        "internal_edges": internal_edges,
        "unresolved": seed_data["unresolved"],
        "bib_to_openalex": seed_data["bib_to_openalex"],
    }


def build_adjacency(nodes, edges):
    node_ids = [n["id"] for n in nodes if "id" in n]
    id_set = set(node_ids)
    out_neighbors = {nid: set() for nid in node_ids}
    in_neighbors = {nid: set() for nid in node_ids}
    for e in edges:
        s = e.get("source")
        t = e.get("target")
        if s in id_set and t in id_set and s != t:
            out_neighbors[s].add(t)
            in_neighbors[t].add(s)
    return node_ids, out_neighbors, in_neighbors


def pagerank(node_ids, out_neighbors, in_neighbors, d=0.85, max_iter=100, tol=1e-8):
    n = len(node_ids)
    if n == 0:
        return {}

    pr = {nid: 1.0 / n for nid in node_ids}
    for it in range(max_iter):
        print(render_progress(it, max_iter, prefix="PageRank iter "), end="", flush=True)
        new_pr = {}
        sink_sum = sum(pr[nid] for nid in node_ids if len(out_neighbors[nid]) == 0)
        delta = 0.0
        for nid in node_ids:
            rank = (1.0 - d) / n
            rank += d * sink_sum / n
            incoming_contrib = 0.0
            for src in in_neighbors[nid]:
                out_deg = len(out_neighbors[src])
                if out_deg > 0:
                    incoming_contrib += pr[src] / out_deg
            rank += d * incoming_contrib
            new_pr[nid] = rank
            delta += abs(new_pr[nid] - pr[nid])
        pr = new_pr
        if delta < tol:
            print(render_progress(it + 1, max_iter, prefix="PageRank iter "), end="", flush=True)
            print()
            break
    else:
        print(render_progress(max_iter, max_iter, prefix="PageRank iter "), end="", flush=True)
        print()
    return pr


def plot_top30_with_neighbors(nodes, edges, scores, top30_ids, output_png, title):
    import matplotlib.pyplot as plt

    top30_set = set(top30_ids)
    neighbors = set()
    for e in edges:
        s = e.get("source")
        t = e.get("target")
        if s in top30_set and t:
            neighbors.add(t)
        if t in top30_set and s:
            neighbors.add(s)

    node_set = top30_set | neighbors
    node_ids = [nid for nid in node_set if nid in scores]
    if not node_ids:
        return

    node_ids.sort(key=lambda nid: scores[nid], reverse=True)
    node_set = set(node_ids)
    all_edges = []
    for i, e in enumerate(edges, start=1):
        if i % 500 == 0 or i == len(edges):
            print(render_progress(i, len(edges), prefix="Collect edges  "), end="", flush=True)
        s = e.get("source")
        t = e.get("target")
        if s in node_set and t in node_set:
            all_edges.append((s, t))
    if edges:
        print()

    id_to_node = {n.get("id"): n for n in nodes}
    years = {}
    cites = {}
    for nid in node_ids:
        meta = id_to_node.get(nid, {})
        years[nid] = 0 if meta.get("year") is None else meta.get("year")
        cites[nid] = 0 if meta.get("cited_by_count") is None else meta.get("cited_by_count")

    fig, ax = plt.subplots(figsize=(14, 9))
    for i, (s, t) in enumerate(all_edges, start=1):
        if i % 500 == 0 or i == len(all_edges):
            print(render_progress(i, len(all_edges), prefix="Draw edges     "), end="", flush=True)
        ax.annotate(
            "",
            xy=(years[t], cites[t]),
            xytext=(years[s], cites[s]),
            arrowprops=dict(arrowstyle="->", lw=0.8, alpha=0.18, color="black"),
        )
    if all_edges:
        print()

    vals = [scores[nid] for nid in node_ids]
    s_min, s_max = min(vals), max(vals)
    span = (s_max - s_min) if s_max > s_min else 1.0
    for i, nid in enumerate(node_ids, start=1):
        if i % 500 == 0 or i == len(node_ids):
            print(render_progress(i, len(node_ids), prefix="Draw nodes     "), end="", flush=True)
        size = 6 + 60 * ((scores[nid] - s_min) / span)
        is_top30 = nid in top30_set
        ax.scatter(
            [years[nid]],
            [cites[nid]],
            s=(size * 2.2) if is_top30 else size,
            alpha=0.8 if is_top30 else 0.55,
            c="#d62728" if is_top30 else "#1f77b4",
        )
    print()

    ax.set_title(title)
    ax.set_xlabel("Publication Year")
    ax.set_ylabel("Cited by count")
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_png, dpi=220)
    plt.close(fig)


def build_graph_structures(nodes, edges):
    import torch

    node_ids = [n["id"] for n in nodes if "id" in n]
    node_index = {nid: i for i, nid in enumerate(node_ids)}
    in_degree = np.zeros(len(node_ids), dtype=np.float32)
    edge_pairs = []
    for e in edges:
        s = e.get("source")
        t = e.get("target")
        if s not in node_index or t not in node_index or s == t:
            continue
        si = node_index[s]
        ti = node_index[t]
        edge_pairs.append((si, ti))
        edge_pairs.append((ti, si))
        in_degree[ti] += 1.0
    for i in range(len(node_ids)):
        edge_pairs.append((i, i))
    edge_index = (
        torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
        if edge_pairs
        else torch.empty((2, 0), dtype=torch.long)
    )
    return node_ids, in_degree, edge_index


def normalize_array(arr):
    arr = np.asarray(arr, dtype=np.float32)
    if arr.size == 0:
        return arr
    mean = float(arr.mean())
    std = float(arr.std())
    if std < 1e-9:
        return arr - mean
    return (arr - mean) / std


def graph_transformer_rank(nodes, edges, epochs=120, lr=1e-3):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sentence_transformers import SentenceTransformer

    node_ids, in_degree, edge_index = build_graph_structures(nodes, edges)
    id_to_node = {n.get("id"): n for n in nodes}

    texts = []
    for nid in node_ids:
        meta = id_to_node.get(nid, {})
        title = meta.get("title") or f"OpenAlex Work {nid}"
        abstract = meta.get("abstract") or ""
        text = (title + " " + abstract).strip()
        texts.append(text)

    print("Encoding node title+abstract with SentenceTransformer: all-MiniLM-L6-v2")
    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    text_emb = encoder.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    x = torch.from_numpy(text_emb.astype(np.float32))

    def segment_softmax(scores, index):
        if scores.numel() == 0:
            return scores
        order = torch.argsort(index)
        idx_sorted = index[order]
        scores_sorted = scores[order]
        _, counts = torch.unique_consecutive(idx_sorted, return_counts=True)
        out_sorted = torch.empty_like(scores_sorted)
        start = 0
        for c in counts.tolist():
            end = start + c
            out_sorted[start:end] = torch.softmax(scores_sorted[start:end], dim=0)
            start = end
        out = torch.empty_like(scores)
        out[order] = out_sorted
        return out

    class GraphTransformerLayer(nn.Module):
        def __init__(self, dim, dropout=0.1):
            super().__init__()
            self.q_proj = nn.Linear(dim, dim)
            self.k_proj = nn.Linear(dim, dim)
            self.v_proj = nn.Linear(dim, dim)
            self.o_proj = nn.Linear(dim, dim)
            self.norm = nn.LayerNorm(dim)
            self.dropout = nn.Dropout(dropout)
            self.scale = math.sqrt(dim)

        def forward(self, h, eidx):
            src = eidx[0]
            dst = eidx[1]
            q = self.q_proj(h)
            k = self.k_proj(h)
            v = self.v_proj(h)
            scores = (q[dst] * k[src]).sum(dim=-1) / self.scale
            alpha = segment_softmax(scores, dst)
            msg = v[src] * alpha.unsqueeze(-1)
            agg = torch.zeros_like(v)
            agg.index_add_(0, dst, msg)
            out = self.dropout(self.o_proj(agg))
            return self.norm(h + out)

    class Ranker(nn.Module):
        def __init__(self, in_dim, hidden=256, layers=2):
            super().__init__()
            self.input_proj = nn.Linear(in_dim, hidden)
            self.layers = nn.ModuleList([GraphTransformerLayer(hidden) for _ in range(layers)])
            self.head = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden, 1),
            )

        def forward(self, h, eidx):
            h = self.input_proj(h)
            for layer in self.layers:
                h = layer(h, eidx)
            return self.head(h).squeeze(-1)

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = x.to(device)
    edge_index = edge_index.to(device)

    target = torch.from_numpy(normalize_array(np.log1p(in_degree))).to(device)

    model = Ranker(in_dim=x.size(1)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        pred = model(x, edge_index)
        src = edge_index[0]
        dst = edge_index[1]
        smooth = (pred[src] - pred[dst]).pow(2).mean() if src.numel() > 0 else pred.new_tensor(0.0)
        loss = F.mse_loss(pred, target) + 0.15 * smooth
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0 or epoch == epochs:
            print(render_progress(epoch, epochs, prefix="Train epoch    "), end="", flush=True)
    print()

    model.eval()
    with torch.no_grad():
        raw = model(x, edge_index).detach().cpu().numpy()
    score_min = float(raw.min()) if len(raw) else 0.0
    score_max = float(raw.max()) if len(raw) else 1.0
    span = score_max - score_min if score_max > score_min else 1.0
    scores = (raw - score_min) / span
    return {nid: float(scores[i]) for i, nid in enumerate(node_ids)}


def write_top30(nodes, scores, score_key, output_json):
    id_to_node = {n.get("id"): n for n in nodes}
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top30 = []
    for nid, score in ranked:
        n = id_to_node.get(nid, {})
        if n.get("year") is None:
            continue
        top30.append(
            {
                "rank": len(top30) + 1,
                "id": nid,
                "title": n.get("title"),
                "year": n.get("year"),
                "doi": n.get("doi"),
                "is_seed": n.get("is_seed", False),
                score_key: score,
            }
        )
        if len(top30) == 30:
            break
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump({"top30": top30}, f, ensure_ascii=False, indent=2)
    return top30


def cmd_build(args):
    graph = build_citation_graph_from_query(
        query=args.query,
        bib_path=args.bib,
        top_k_each=max(1, args.top_k_each),
        hops=max(1, args.hops),
        per_page=max(1, args.per_page),
        max_pages=max(1, args.max_pages),
        hop_top_k=max(1, args.hop_top_k),
    )
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(graph, f, ensure_ascii=False, indent=2)
    print(
        f"Done. Query='{graph['meta']['query']}', seeds={graph['meta']['seed_entries']}, hops={graph['meta']['max_hops']}. "
        f"Nodes={len(graph['nodes'])}, Edges={len(graph['edges'])}."
    )
    print(f"Saved to {args.output}")


def cmd_pagerank(args):
    nodes, edges = load_graph(args.input)
    node_ids, out_neighbors, in_neighbors = build_adjacency(nodes, edges)
    scores = pagerank(node_ids, out_neighbors, in_neighbors, d=args.d, max_iter=args.max_iter, tol=args.tol)
    top30 = write_top30(nodes, scores, "pagerank", args.output)
    plot_top30_with_neighbors(
        nodes,
        edges,
        scores,
        [x["id"] for x in top30],
        args.plot,
        "Top-30 Papers + Neighbors (x=Year, y=Citation Count)",
    )
    print(f"Done. Computed PageRank for {len(node_ids)} nodes and {len(edges)} edges.")
    print(f"Saved top-30 JSON to {args.output}")
    print(f"Saved top-30+neighbors plot to {args.plot}")


def cmd_graph_transformer(args):
    nodes, edges = load_graph(args.input)
    scores = graph_transformer_rank(nodes, edges, epochs=args.epochs, lr=args.lr)
    top30 = write_top30(nodes, scores, "graph_transformer_score", args.output)
    plot_top30_with_neighbors(
        nodes,
        edges,
        scores,
        [x["id"] for x in top30],
        args.plot,
        "Graph Transformer Top-30 Papers + Neighbors (x=Year, y=Citation Count)",
    )
    print(f"Done. Ranked {len(nodes)} nodes and {len(edges)} edges with Graph Transformer.")
    print(f"Saved top-30 JSON to {args.output}")
    print(f"Saved top-30+neighbors plot to {args.plot}")


def main():
    parser = argparse.ArgumentParser(description="CiteGNN unified pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Build citation graph from local .bib seeds")
    p_build.add_argument("--bib", default="test.bib", help="Local BibTeX seed file")
    p_build.add_argument("--query", default="softmax bottleneck", help="Query for title/abstract retrieval")
    p_build.add_argument("--top-k-each", type=int, default=100, help="Top-k for title BM25 and abstract BM25")
    p_build.add_argument("--hops", type=int, default=10, help="Citation expansion hops")
    p_build.add_argument("--hop-top-k", type=int, default=100, help="Per-hop BM25 top-k for next frontier")
    p_build.add_argument("--per-page", type=int, default=200, help="OpenAlex per-page")
    p_build.add_argument("--max-pages", type=int, default=3, help="OpenAlex max pages")
    p_build.add_argument("--output", default="citation_graph.json", help="Output graph JSON")
    p_build.set_defaults(func=cmd_build)

    p_pr = sub.add_parser("pagerank", help="Run PageRank ranking and plot top30+neighbors")
    p_pr.add_argument("--input", default="citation_graph.json", help="Input graph JSON")
    p_pr.add_argument("--output", default="pagerank_top10.json", help="Output top-30 JSON")
    p_pr.add_argument("--plot", default="pagerank_top10_neighbors.png", help="Output top-30+neighbors PNG")
    p_pr.add_argument("--d", type=float, default=0.85, help="PageRank damping")
    p_pr.add_argument("--max-iter", type=int, default=100, help="PageRank max iterations")
    p_pr.add_argument("--tol", type=float, default=1e-8, help="PageRank tolerance")
    p_pr.set_defaults(func=cmd_pagerank)

    p_gt = sub.add_parser("graph-transformer", help="Run Graph Transformer ranking and plot")
    p_gt.add_argument("--input", default="citation_graph.json", help="Input graph JSON")
    p_gt.add_argument("--output", default="graph_transformer_top10.json", help="Output top-30 JSON")
    p_gt.add_argument("--plot", default="graph_transformer_top10_neighbors.png", help="Output top-30+neighbors PNG")
    p_gt.add_argument("--epochs", type=int, default=120, help="Training epochs")
    p_gt.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    p_gt.set_defaults(func=cmd_graph_transformer)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
