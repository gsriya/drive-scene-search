# drive-scene-search

Search a fleet of driving logs with plain text, such as *"pedestrian crossing at night in the rain"*. Built in Python as my application project for Woven by Toyota's Software Engineering Intern, Data Search role.

Its parts map to the team's stack:
- a vector index written from scratch;
- a SQL warehouse (DuckDB, standing in for BigQuery or Snowflake);
- an ingestion queue that copes with what Kafka and SQS do in practice;
- a measured answer to the hardest part of the problem: **vector search combined with filters**.

> **Honest scope.** I could not download a vision-language model in my build environment, so the scene embeddings are **synthetic**. Each scene's vector is built from concept vectors (weather, time of day, road type, objects, events) plus noise. Concepts a camera model would confuse share direction: rain with fog, pedestrian with cyclist, dusk with night, bus with truck. Because every scene's true tags are known, every query has an exact list of right answers, so recall and precision are measured, not guessed. Swapping in real CLIP or VLM embeddings changes `scenes.py` only.

## Pipeline

```
scene records ──► Queue (Kafka/SQS stand-in) ──► consume: validate, dead-letter, dedupe
                                                         │
                                                         ▼
                                        DuckDB warehouse (scene tags, SQL)
text query ──► parse ──► tag words ──► SQL filter ──► matching scene ids
                    └──► other words ──► embedding ──► vector index (exact / IVF / filtered IVF)
                                                         │
                                         planner picks exact or filtered IVF by filter size
```

## Results

All results below come from `python -m dss.evaluate` and are in `docs/results.json`. The fleet has 200,000 scenes with 128-dimensional embeddings, and the whole run takes 17 s on 2 CPU cores.

### 1. Ingestion

The queue received 200,000 scenes, plus 3,954 redelivered duplicates and 1,004 malformed records.

- **200,000 rows** were written to the warehouse, exactly the number expected. Upserts keyed on `scene_id` make redelivered messages harmless.
- **All 1,004 malformed records** went to the dead-letter list with a reason, and none of them blocked the stream.

### 2. Approximate search: IVF, k-means with 256 lists

Recall is measured against exact search over 200 queries:

| nprobe | recall@10 | ms/query |
|---|---|---|
| exact | 1.000 | 9.35 |
| 4 | 0.855 | 0.47 |
| **8** | **0.937** | **0.82** |
| 16 | 0.984 | 1.63 |
| 32 | 0.998 | 3.67 |

### 3. Vector search with filters: the main experiment

Engineers usually search for rare combinations, such as an animal in fog at night. Three ways to combine a filter with vector search:

- **post-filter:** take the 100 nearest neighbours by vector, then drop the ones that fail the filter.
- **pre-filter:** ask SQL for the matching ids, then search only those exactly. This is always correct, but its cost grows with the match count.
- **filtered IVF:** walk the clusters nearest-first, score only the rows that pass the filter, and keep going until enough candidates are seen.

Recall@10 is measured against the exact pre-filter answer, over 60 queries per filter:

| filter | matching scenes | post-filter | filtered IVF | pre-filter (exact) |
|---|---|---|---|---|
| weather = clear | 140,171 (70%) | 0.847 (1.35 ms) | 0.847 (1.03 ms) | 1.0 (29.2 ms) |
| time = night | 40,236 (20%) | 0.963 | 0.963 (1.23 ms) | 1.0 (13.6 ms) |
| weather = fog | 13,800 (6.9%) | 0.913 | 0.913 (0.49 ms) | 1.0 (3.4 ms) |
| fog AND night | 2,828 (1.4%) | 0.997 | 0.997 (0.32 ms) | 1.0 (2.2 ms) |
| snow AND night AND rural | 272 (0.14%) | 0.960 | 0.960 (0.11 ms) | 1.0 (2.1 ms) |
| **fog AND night AND animal** | **46 (0.02%)** | **0.245** | **0.970 (0.07 ms)** | 1.0 (1.7 ms) |

**What it shows:**
- **Post-filtering breaks on very rare filters.** The few matching scenes are rarely among the top 100 vector hits, so recall falls to 0.245.
- **Filtered IVF** fixes that at a fraction of a millisecond.
- **Pre-filtering** is always right, but it gets 17× slower as filters get broad (1.7 ms up to 29 ms).

So `dss/search.py` uses a planner: exact search when 20,000 or fewer scenes match, filtered IVF above that.

### 4. Text queries: hybrid vs vector-only

There are 20 natural-language queries, each with exact relevant sets. Tag words (weather, time of day, road type) become SQL filters, and the rest stays in the vector.

On clean embeddings both approaches do well: precision@10 is 0.995 for vector-only and 1.0 for hybrid. Real embeddings get worse at night, in fog and in new cities, so I swept the embedding noise:

| embedding noise | vector-only P@10 | hybrid (SQL tags + vector) P@10 |
|---|---|---|
| 0.15 | 1.00 | 1.00 |
| 0.30 | 0.80 | 0.985 |
| 0.45 | 0.49 | **0.865** |
| 0.60 | 0.27 | **0.735** |

When embeddings degrade, the exact tags hold precision up. Vector-only search confuses fog with rain and dusk with night. Hybrid search can't, because those come from labels.

## Limitations, and what I'd do next

- **Synthetic embeddings and tags.** Next would be real VLM embeddings (for example CLIP) of camera frames, with tags from perception output.
- **Single-process demo.** The queue is in-process, and DuckDB stands in for BigQuery. In production the consumer would be a Flyte task reading Kafka or SQS and writing to BigQuery, with the index stored in Elasticsearch or a vector database.
- **Flat index.** IVF only; HNSW or IVF-PQ would cut memory at 100M-scene scale.
- **Rule-based parser.** It uses a word list. A small LLM could map free text to filters, checked against the schema.

## Run

```bash
pip install -r requirements.txt
pytest -q                       # 9 tests
python -m dss.evaluate          # all experiments -> docs/results.json
```

```python
from dss.search import search   # see tests/test_search.py for a full setup
ids, plan = search("deer on a countryside road in fog", fleet, warehouse, exact, ivf)
```

Code: `dss/scenes.py` (fleet), `dss/ingest.py` (queue and consumer), `dss/warehouse.py` (DuckDB), `dss/index.py` (exact, IVF and filtered search), `dss/query.py` (text parser), `dss/search.py` (planner), `dss/evaluate.py`.

Built by Sriya Gurrawar, MSc Cloud Computing, University of East London.
