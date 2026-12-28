"""Scene metadata in a SQL warehouse. DuckDB runs locally and stands in for
BigQuery/Snowflake: same idea (columnar, SQL), no server to manage."""
import duckdb
import numpy as np
import pandas as pd

from .scenes import EVENTS, OBJECTS


class Warehouse:
    def __init__(self):
        self.con = duckdb.connect()
        self.con.execute("""
            CREATE TABLE scenes (
                scene_id BIGINT PRIMARY KEY, drive_id BIGINT, weather VARCHAR,
                time_of_day VARCHAR, road VARCHAR, speed_kmh DOUBLE,
                """ + ", ".join(f"{c} BOOLEAN" for c in OBJECTS + EVENTS) + ")")

    def insert(self, rows: pd.DataFrame) -> int:
        """Idempotent upsert: re-delivered messages (at-least-once queues) don't duplicate."""
        self.con.register("incoming", rows)
        self.con.execute("INSERT OR REPLACE INTO scenes SELECT * FROM incoming")
        self.con.unregister("incoming")
        return len(rows)

    def count(self) -> int:
        return self.con.execute("SELECT count(*) FROM scenes").fetchone()[0]

    def ids_where(self, filters: dict) -> np.ndarray:
        """filters: {'weather': 'rain', 'pedestrian': True, 'speed_kmh>': 50} -> matching ids.
        Values are passed as parameters, never pasted into the SQL string."""
        allowed_cols = {"weather", "time_of_day", "road"} | set(OBJECTS) | set(EVENTS)
        where, params = [], []
        for key, val in filters.items():
            if key == "speed_kmh>":
                where.append("speed_kmh > ?")
            elif key in allowed_cols:
                where.append(f"{key} = ?")
            else:
                raise ValueError(f"unknown filter {key}")
            params.append(val)
        sql = "SELECT scene_id FROM scenes" + (" WHERE " + " AND ".join(where) if where else "")
        return self.con.execute(sql + " ORDER BY scene_id", params).fetchnumpy()["scene_id"].astype(np.int64)
