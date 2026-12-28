import numpy as np
import pandas as pd
import pytest

from dss.index import ExactIndex, IVFIndex, post_filter
from dss.ingest import COLUMNS, Queue, consume
from dss.query import embed, parse
from dss.scenes import make_fleet, relevant
from dss.search import search
from dss.warehouse import Warehouse


@pytest.fixture(scope="module")
def setup():
    fleet = make_fleet(20_000, seed=3)
    wh = Warehouse()
    wh.insert(pd.DataFrame({c: fleet.tags[c] for c in COLUMNS}))
    return fleet, wh, ExactIndex(fleet.emb), IVFIndex(fleet.emb, n_lists=64)


def test_parse_splits_tags_from_vector_terms():
    found, vec, filters = parse("Pedestrian crossing at night in the rain at an intersection")
    assert filters == {"time_of_day": "night", "weather": "rain", "road": "junction"}
    assert vec == ["pedestrian"] and set(found) >= {"pedestrian", "night", "rain", "junction"}


def test_parse_phrases_and_synonyms():
    _, vec, filters = parse("emergency stop behind a lorry on the motorway")
    assert set(vec) == {"hard_brake", "truck"} and filters == {"road": "highway"}


def test_warehouse_filters_match_numpy(setup):
    fleet, wh, _, _ = setup
    ids = wh.ids_where({"weather": "fog", "pedestrian": True})
    expect = np.flatnonzero((fleet.tags["weather"] == "fog") & fleet.tags["pedestrian"])
    assert np.array_equal(ids, expect)


def test_warehouse_rejects_unknown_column(setup):
    with pytest.raises(ValueError):
        setup[1].ids_where({"weather; DROP TABLE scenes": "x"})


def test_ivf_matches_exact_when_probing_everything(setup):
    fleet, _, exact, ivf = setup
    q = fleet.emb[7]
    assert list(ivf.search(q, 10, nprobe=64)) == list(exact.search(q, 10))


def test_filtered_ivf_only_returns_allowed(setup):
    fleet, wh, _, ivf = setup
    ids = wh.ids_where({"weather": "snow", "time_of_day": "night"})
    mask = np.zeros(len(fleet.emb), dtype=bool); mask[ids] = True
    got, _ = ivf.search_filtered(embed(["truck"], fleet.concepts), 10, mask)
    assert len(got) == 10 and mask[got].all()


def test_post_filter_starves_on_rare_filters(setup):
    fleet, wh, _, ivf = setup
    ids = wh.ids_where({"weather": "fog", "time_of_day": "night", "animal": True})
    mask = np.zeros(len(fleet.emb), dtype=bool); mask[ids] = True
    got = post_filter(ivf, embed(["animal"], fleet.concepts), 10, mask, nprobe=2)
    assert len(got) < min(10, len(ids))          # the failure mode this project measures


def test_search_results_are_relevant(setup):
    fleet, wh, exact, ivf = setup
    text = "cyclist at a junction in fog"
    got, info = search(text, fleet, wh, exact, ivf)
    rel = set(relevant(fleet, parse(text)[0]).tolist())
    assert info["plan"] == "pre_filter_exact" and all(i in rel for i in got)


def test_ingestion_dedupes_and_dead_letters():
    fleet = make_fleet(2_000, seed=4)
    wh = Warehouse()
    q = Queue()
    rows = pd.DataFrame({c: fleet.tags[c] for c in COLUMNS}).to_dict("records")
    for r in rows:
        q.publish(r)
    for r in rows[:50]:
        q.publish(dict(r))                      # redelivered
    bad = dict(rows[0]); bad["weather"] = "hail"
    q.publish(bad)
    stats, dead = consume(q, wh, batch_size=300)
    assert wh.count() == 2_000 and stats["dead_letter"] == 1 and dead[0][1] == "unknown category"
