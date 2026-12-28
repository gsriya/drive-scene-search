"""Ingestion: a small in-process stand-in for Kafka/SQS.

Real queues deliver at least once, so the consumer must cope with duplicates,
and malformed records must not block the stream. Messages are consumed in
batches; bad ones go to a dead-letter list with the reason; the warehouse
upsert makes redelivery harmless.
"""
from collections import deque

import pandas as pd

from .scenes import EVENTS, OBJECTS, ROAD, TIME, WEATHER

COLUMNS = ["scene_id", "drive_id", "weather", "time_of_day", "road", "speed_kmh"] + OBJECTS + EVENTS


class Queue:
    def __init__(self):
        self._q = deque()

    def publish(self, msg: dict):
        self._q.append(msg)

    def poll(self, max_messages: int) -> list:
        out = []
        while self._q and len(out) < max_messages:
            out.append(self._q.popleft())
        return out

    def __len__(self):
        return len(self._q)


def validate(msg: dict):
    """Returns an error string, or None if the record is usable."""
    missing = [c for c in COLUMNS if c not in msg]
    if missing:
        return f"missing {missing[0]}"
    if msg["weather"] not in WEATHER or msg["time_of_day"] not in TIME or msg["road"] not in ROAD:
        return "unknown category"
    if not (0 <= float(msg["speed_kmh"]) < 400):
        return "speed out of range"
    return None


def consume(queue: Queue, warehouse, batch_size: int = 5000):
    stats = {"received": 0, "written": 0, "dead_letter": 0, "batches": 0}
    dead = []
    while len(queue):
        batch = queue.poll(batch_size)
        stats["received"] += len(batch)
        good = []
        for m in batch:
            err = validate(m)
            if err:
                dead.append((m.get("scene_id"), err))
            else:
                good.append(m)
        if good:
            df = pd.DataFrame(good)[COLUMNS].drop_duplicates("scene_id", keep="last")
            stats["written"] += warehouse.insert(df)
        stats["batches"] += 1
    stats["dead_letter"] = len(dead)
    return stats, dead
