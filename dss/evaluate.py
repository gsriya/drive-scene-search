"""Runs all experiments and writes docs/results.json.

1. ingestion   : duplicates and malformed records through the queue
2. ann         : IVF recall@10 and latency against exact search, by nprobe
3. filtered    : post-filter vs pre-filter vs filtered-IVF as filters get rarer
4. queries     : natural-language queries, vector-only vs hybrid (SQL filters + vector)
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .index import ExactIndex, IVFIndex, post_filter, pre_filter
from .ingest import COLUMNS, Queue, consume
from .query import embed, parse
from .scenes import EVENTS, OBJECTS, make_fleet, relevant
from .warehouse import Warehouse

K = 10

NL_QUERIES = [
    "pedestrian crossing at night in the rain",
    "cyclist at a junction in fog",
    "hard brake behind a truck on the motorway at night",
    "animal on a rural road at dusk",
    "roadworks in the city in snow",
    "bus at a red light in the rain",
    "cut in by a lorry on the highway",
    "people at an intersection at sunset",
    "bike in the countryside at night",
    "emergency stop for a pedestrian in the city",
    "deer on a countryside road in fog",
    "construction on the motorway at night",
    "cyclist and bus in urban rain",
    "lane change next to a truck in snow",
    "red light at a junction at night",
    "pedestrian and cyclist at dusk",
    "hard brake in foggy weather",
    "truck and roadworks on a rural road",
    "bus in snowy weather in town",
    "animal at night",
]


def ms(t0):
    return (time.perf_counter() - t0) * 1000


def run_ingestion(fleet, wh, seed=0):
    rng = np.random.default_rng(seed)
    n = len(fleet.emb)
    df = pd.DataFrame({c: fleet.tags[c] for c in COLUMNS})
    records = df.to_dict("records")
    q = Queue()
    dup = bad = 0
    for r in records:
        q.publish(r)
        if rng.random() < 0.02:                 # redelivered message
            q.publish(dict(r)); dup += 1
        if rng.random() < 0.005:                # malformed message
            broken = dict(r)
            if rng.random() < 0.5:
                broken.pop("weather")
            else:
                broken["speed_kmh"] = -5
            q.publish(broken); bad += 1
    t0 = time.perf_counter()
    stats, dead = consume(q, wh)
    stats["seconds"] = round(ms(t0) / 1000, 2)
    stats.update(injected_duplicates=dup, injected_malformed=bad,
                 rows_in_warehouse=wh.count(), expected_rows=n)
    return stats


def run_ann(fleet, exact, ivf, n_q=200, seed=1):
    rng = np.random.default_rng(seed)
    qs = fleet.emb[rng.choice(len(fleet.emb), n_q, replace=False)]
    truth, t0 = [], time.perf_counter()
    for q in qs:
        truth.append(set(exact.search(q, K)))
    exact_ms = ms(t0) / n_q
    rows = [{"method": "exact", "nprobe": None, "recall_at_10": 1.0, "ms_per_query": round(exact_ms, 2)}]
    for nprobe in (1, 2, 4, 8, 16, 32):
        hits, t0 = 0, time.perf_counter()
        for q, tr in zip(qs, truth):
            hits += len(tr & set(ivf.search(q, K, nprobe)))
        rows.append({"method": "ivf", "nprobe": nprobe, "recall_at_10": round(hits / (K * n_q), 3),
                     "ms_per_query": round(ms(t0) / n_q, 2)})
    return rows


def run_filtered(fleet, wh, exact, ivf, n_q=60, seed=2):
    rng = np.random.default_rng(seed)
    cases = [
        ("weather = clear", {"weather": "clear"}),
        ("time = night", {"time_of_day": "night"}),
        ("weather = fog", {"weather": "fog"}),
        ("fog AND night", {"weather": "fog", "time_of_day": "night"}),
        ("snow AND night AND rural", {"weather": "snow", "time_of_day": "night", "road": "rural"}),
        ("fog AND night AND animal", {"weather": "fog", "time_of_day": "night", "animal": True}),
    ]
    out = []
    for name, f in cases:
        allowed_ids = wh.ids_where(f)
        mask = np.zeros(len(fleet.emb), dtype=bool)
        mask[allowed_ids] = True
        res = {"filter": name, "matching_scenes": int(len(allowed_ids)),
               "selectivity_pct": round(100 * len(allowed_ids) / len(fleet.emb), 3)}
        acc = {"post_filter": [0, 0.0], "pre_filter": [0, 0.0], "filtered_ivf": [0, 0.0]}
        probes = []
        for _ in range(n_q):
            terms = list(rng.choice(OBJECTS + EVENTS, 1 + rng.integers(0, 2), replace=False))
            # a real query names everything ("animal in fog at night"), so embed the filter too
            terms += [v for v in f.values() if isinstance(v, str)]
            q = embed(terms, fleet.concepts)
            t0 = time.perf_counter()
            ids = wh.ids_where(f)
            truth = pre_filter(exact, q, K, ids)
            acc["pre_filter"][1] += ms(t0)
            acc["pre_filter"][0] += len(truth)
            want = set(truth)
            denom = max(1, len(want))
            t0 = time.perf_counter(); got = post_filter(ivf, q, K, mask)
            acc["post_filter"][1] += ms(t0); acc["post_filter"][0] += len(want & set(got)) / denom * len(want)
            t0 = time.perf_counter(); got, p = ivf.search_filtered(q, K, mask)
            acc["filtered_ivf"][1] += ms(t0); acc["filtered_ivf"][0] += len(want & set(got)) / denom * len(want)
            probes.append(p)
        total = max(1, acc["pre_filter"][0])
        for m, (hit, t) in acc.items():
            res[m] = {"recall_at_10": round(hit / total, 3) if m != "pre_filter" else 1.0,
                      "ms_per_query": round(t / n_q, 2)}
        res["filtered_ivf"]["mean_lists_probed"] = round(float(np.mean(probes)), 1)
        out.append(res)
    return out


def run_queries(fleet, wh, exact, ivf):
    rows = []
    for text in NL_QUERIES:
        found, vec_terms, filters = parse(text)
        rel = set(relevant(fleet, found).tolist())
        q_all = embed(found, fleet.concepts)
        vec_only = ivf.search(q_all, K, nprobe=16)
        ids = wh.ids_where(filters) if filters else np.arange(len(fleet.emb))
        q_h = embed(vec_terms if vec_terms else found, fleet.concepts)
        hybrid = exact.search(q_h, K, subset=ids)
        cap = min(K, len(rel))
        rows.append({"query": text, "concepts": found, "sql_filters": filters,
                     "relevant_scenes": len(rel),
                     "vector_only_p_at_10": round(sum(i in rel for i in vec_only) / max(1, cap), 2),
                     "hybrid_p_at_10": round(sum(i in rel for i in hybrid) / max(1, cap), 2)})
    return rows


def run_noise_sweep(noises=(0.15, 0.3, 0.45, 0.6), n=100_000):
    """Embeddings get worse at night, in fog, or in a new city. Does search hold up?"""
    rows = []
    for noise in noises:
        fl = make_fleet(n, noise=noise)
        wh2 = Warehouse()
        wh2.insert(pd.DataFrame({c: fl.tags[c] for c in COLUMNS}))
        ex2, ivf2 = ExactIndex(fl.emb), IVFIndex(fl.emb, n_lists=128)
        qs = run_queries(fl, wh2, ex2, ivf2)
        rows.append({"embedding_noise": noise,
                     "vector_only_mean_p_at_10": round(float(np.mean([r["vector_only_p_at_10"] for r in qs])), 3),
                     "hybrid_mean_p_at_10": round(float(np.mean([r["hybrid_p_at_10"] for r in qs])), 3)})
        print(rows[-1], flush=True)
    return rows


def main(n=200_000, out="docs/results.json"):
    t0 = time.perf_counter()
    fleet = make_fleet(n)
    wh = Warehouse()
    ingestion = run_ingestion(fleet, wh)
    exact = ExactIndex(fleet.emb)
    tb = time.perf_counter()
    ivf = IVFIndex(fleet.emb, n_lists=256)
    build_s = round(ms(tb) / 1000, 2)
    result = {
        "scenes": n, "dim": int(fleet.emb.shape[1]), "ivf_lists": 256, "ivf_build_seconds": build_s,
        "ingestion": ingestion,
        "ann": run_ann(fleet, exact, ivf),
        "filtered": run_filtered(fleet, wh, exact, ivf),
        "queries": run_queries(fleet, wh, exact, ivf),
    }
    qs = result["queries"]
    result["queries_summary"] = {
        "vector_only_mean_p_at_10": round(float(np.mean([r["vector_only_p_at_10"] for r in qs])), 3),
        "hybrid_mean_p_at_10": round(float(np.mean([r["hybrid_p_at_10"] for r in qs])), 3),
    }
    result["noise_sweep"] = run_noise_sweep()
    result["total_seconds"] = round(ms(t0) / 1000, 1)
    Path(out).parent.mkdir(exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "queries"}, indent=2))


if __name__ == "__main__":
    main()
