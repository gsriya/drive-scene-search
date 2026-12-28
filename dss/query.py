"""Natural-language query -> (embedding, structured filters).

"pedestrian crossing at night in the rain at a junction" becomes
    vector part : pedestrian
    filters     : time_of_day = night, weather = rain, road = junction
Tag-like words (weather, time, road type) are exact in the warehouse, so they go
to SQL. Things the labeller may miss or the camera may confuse stay in the vector.
"""
import re

import numpy as np

from .scenes import EVENTS, OBJECTS, ROAD, TIME, WEATHER

SYNONYMS = {
    "rainy": "rain", "raining": "rain", "wet": "rain", "foggy": "fog", "mist": "fog",
    "snowy": "snow", "snowing": "snow", "sunny": "clear",
    "dark": "night", "nighttime": "night", "evening": "dusk", "sunset": "dusk", "daytime": "day",
    "motorway": "highway", "city": "urban", "town": "urban", "countryside": "rural",
    "intersection": "junction", "crossroads": "junction",
    "pedestrians": "pedestrian", "person": "pedestrian", "people": "pedestrian", "walker": "pedestrian",
    "bike": "cyclist", "bicycle": "cyclist", "cyclists": "cyclist", "lorry": "truck", "hgv": "truck",
    "trucks": "truck", "buses": "bus", "roadworks": "construction", "deer": "animal", "dog": "animal",
    "braking": "hard_brake", "brake": "hard_brake", "cutting": "cut_in", "cut-in": "cut_in",
}
PHRASES = {"red light": "red_light", "traffic light": "red_light", "hard brake": "hard_brake",
           "emergency stop": "hard_brake", "cut in": "cut_in", "lane change": "lane_change"}


def parse(text: str):
    t = text.lower()
    found = []
    for p, c in PHRASES.items():
        if p in t:
            found.append(c)
            t = t.replace(p, " ")
    for w in re.findall(r"[a-z_-]+", t):
        c = SYNONYMS.get(w, w)
        if c in WEATHER + TIME + ROAD + OBJECTS + EVENTS and c not in found:
            found.append(c)
    filters, vector_terms = {}, []
    for c in found:
        if c in WEATHER:
            filters["weather"] = c
        elif c in TIME:
            filters["time_of_day"] = c
        elif c in ROAD:
            filters["road"] = c
        else:
            vector_terms.append(c)
    return found, vector_terms, filters


def embed(terms: list, concepts: dict) -> np.ndarray:
    v = np.sum([concepts[t] for t in terms], axis=0)
    return (v / np.linalg.norm(v)).astype(np.float32)
