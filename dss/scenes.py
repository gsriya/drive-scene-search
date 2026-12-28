"""Synthetic fleet of driving scenes with known ground truth.

Each scene has structured tags (what a perception/labelling pipeline would emit)
and an embedding that stands in for a vision-language model's image embedding.

The embedding is built from concept vectors, with two realistic flaws:
  - noise, so the vector alone is never perfectly reliable
  - confusable concepts share direction (rain~fog, pedestrian~cyclist,
    dusk~night, bus~truck), like real VLM embeddings do
Because the tags are known, every query has an exact list of relevant scenes.
"""
from dataclasses import dataclass

import numpy as np

DIM = 128
WEATHER = ["clear", "rain", "fog", "snow"]
TIME = ["day", "dusk", "night"]
ROAD = ["highway", "urban", "rural", "junction"]
OBJECTS = ["pedestrian", "cyclist", "truck", "bus", "red_light", "construction", "animal"]
EVENTS = ["hard_brake", "cut_in", "lane_change"]
CONCEPTS = WEATHER + TIME + ROAD + OBJECTS + EVENTS

# pairs that look alike to a camera model: they share part of their direction
CONFUSABLE = [("rain", "fog"), ("pedestrian", "cyclist"), ("dusk", "night"),
              ("bus", "truck"), ("hard_brake", "cut_in")]

# how often each thing appears (rare combinations are what engineers search for)
P_WEATHER = [0.70, 0.18, 0.07, 0.05]
P_TIME = [0.65, 0.15, 0.20]
P_ROAD = [0.35, 0.40, 0.15, 0.10]
P_OBJ = {"pedestrian": 0.25, "cyclist": 0.10, "truck": 0.30, "bus": 0.12,
         "red_light": 0.20, "construction": 0.05, "animal": 0.01}
P_EVENT = {"hard_brake": 0.04, "cut_in": 0.06, "lane_change": 0.20}


def concept_vectors(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    vecs = {c: rng.standard_normal(DIM) for c in CONCEPTS}
    for a, b in CONFUSABLE:            # make the pair 60% similar
        shared = rng.standard_normal(DIM)
        vecs[a] = 0.6 * shared + 0.8 * vecs[a]
        vecs[b] = 0.6 * shared + 0.8 * vecs[b]
    return {c: v / np.linalg.norm(v) for c, v in vecs.items()}


@dataclass
class Fleet:
    tags: dict              # column name -> numpy array (one value per scene)
    emb: np.ndarray         # (n, DIM) float32, unit length
    concepts: dict          # concept -> unit vector


def make_fleet(n: int = 200_000, seed: int = 0, noise: float = 0.15) -> Fleet:
    rng = np.random.default_rng(seed)
    cv = concept_vectors(seed)
    tags = {
        "scene_id": np.arange(n),
        "drive_id": np.repeat(np.arange(n // 50 + 1), 50)[:n],
        "weather": rng.choice(WEATHER, n, p=P_WEATHER),
        "time_of_day": rng.choice(TIME, n, p=P_TIME),
        "road": rng.choice(ROAD, n, p=P_ROAD),
        "speed_kmh": np.round(rng.gamma(4, 12, n), 1),
    }
    # objects are more likely in some places (pedestrians in towns, animals on rural roads)
    urban = np.isin(tags["road"], ["urban", "junction"])
    rural = tags["road"] == "rural"
    for o, p in P_OBJ.items():
        boost = np.where(urban, 1.6, 1.0) if o in ("pedestrian", "cyclist", "red_light", "bus") else 1.0
        if o == "animal":
            boost = np.where(rural, 6.0, 0.4)
        tags[o] = rng.random(n) < np.clip(p * boost, 0, 0.95)
    for e, p in P_EVENT.items():
        tags[e] = rng.random(n) < p

    emb = noise * rng.standard_normal((n, DIM))
    for col, values in (("weather", WEATHER), ("time_of_day", TIME), ("road", ROAD)):
        for v in values:
            emb[tags[col] == v] += cv[v] * (0.6 if col == "road" else 1.0)
    for c in OBJECTS + EVENTS:
        emb[tags[c]] += cv[c]
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return Fleet(tags=tags, emb=emb.astype(np.float32), concepts=cv)


def relevant(fleet: Fleet, concepts: list) -> np.ndarray:
    """Ground truth: scenes that really contain every concept in the query."""
    mask = np.ones(len(fleet.emb), dtype=bool)
    for c in concepts:
        if c in WEATHER:
            mask &= fleet.tags["weather"] == c
        elif c in TIME:
            mask &= fleet.tags["time_of_day"] == c
        elif c in ROAD:
            mask &= fleet.tags["road"] == c
        else:
            mask &= fleet.tags[c]
    return np.flatnonzero(mask)
