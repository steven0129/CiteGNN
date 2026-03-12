#!/usr/bin/env python3
import argparse
import json
import math

import matplotlib.pyplot as plt


def render_progress(current, total, width=40, prefix=""):
    if total <= 0:
        bar = "-" * width
        return f"\r{prefix}[{bar}] 0/0"
    ratio = current / total
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    return f"\r{prefix}[{bar}] {current}/{total} ({ratio * 100:5.1f}%)"


def load_graph(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    nodes = data.get("nodes", [])
    edges = data.get("edges", [])
    return nodes, edges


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


def shorten_title(title, max_len=42):
    if not title:
        return "(no title)"
    return title if len(title) <= max_len else title[: max_len - 1] + "…"


def plot_top30_with_neighbors(nodes, edges, scores, top30_ids, output_png):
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
    n = len(node_ids)
    if n == 0:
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
        year = meta.get("year")
        cited_by = meta.get("cited_by_count")
        if year is None:
            year = 0
        if cited_by is None:
            cited_by = 0
        years[nid] = year
        cites[nid] = cited_by

    fig, ax = plt.subplots(figsize=(14, 9))

    for i, (s, t) in enumerate(all_edges, start=1):
        if i % 500 == 0 or i == len(all_edges):
            print(render_progress(i, len(all_edges), prefix="Draw edges     "), end="", flush=True)
        x1, y1 = years[s], cites[s]
        x2, y2 = years[t], cites[t]
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", lw=0.8, alpha=0.18, color="black"),
        )
    if all_edges:
        print()

    score_values = [scores[nid] for nid in node_ids]
    s_min, s_max = min(score_values), max(score_values)
    span = (s_max - s_min) if s_max > s_min else 1.0

    for i, nid in enumerate(node_ids, start=1):
        if i % 500 == 0 or i == len(node_ids):
            print(render_progress(i, len(node_ids), prefix="Draw nodes     "), end="", flush=True)
        x, y = years[nid], cites[nid]
        size = 6 + 60 * ((scores[nid] - s_min) / span)
        is_top30 = nid in top30_set
        ax.scatter(
            [x],
            [y],
            s=(size * 2.2) if is_top30 else size,
            alpha=0.8 if is_top30 else 0.55,
            c="#d62728" if is_top30 else "#1f77b4",
        )
    if node_ids:
        print()

    ax.set_title("Top-30 Papers + Neighbors (x=Year, y=Citation Count)")
    ax.set_xlabel("Publication Year")
    ax.set_ylabel("Cited by count")
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_png, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compute PageRank and draw top-30 relations")
    parser.add_argument("--input", default="citation_graph.json", help="Input graph JSON")
    parser.add_argument("--output", default="pagerank_top10.json", help="Output top-10 JSON")
    parser.add_argument(
        "--plot",
        default="pagerank_top10_neighbors.png",
        help="Output top-30+neighbors relation PNG",
    )
    args = parser.parse_args()

    nodes, edges = load_graph(args.input)
    node_ids, out_neighbors, in_neighbors = build_adjacency(nodes, edges)
    scores = pagerank(node_ids, out_neighbors, in_neighbors)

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
                "pagerank": score,
            }
        )

        if len(top30) == 30:
            break

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"top30": top30}, f, ensure_ascii=False, indent=2)

    top30_ids = [item["id"] for item in top30]
    plot_top30_with_neighbors(nodes, edges, scores, top30_ids, args.plot)

    print(f"Done. Computed PageRank for {len(node_ids)} nodes and {len(edges)} edges.")
    print(f"Saved top-30 JSON to {args.output}")
    print(f"Saved top-30+neighbors plot to {args.plot}")


if __name__ == "__main__":
    main()
