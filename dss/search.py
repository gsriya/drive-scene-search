"""One entry point: text in, scene ids out.

Plan: tag words become SQL filters. If the filter leaves few scenes, search them
exactly (cheap and perfect); otherwise use the filter-aware IVF index."""
import numpy as np

from .index import ExactIndex, IVFIndex
from .query import embed, parse

EXACT_BELOW = 20_000     # below this many matching scenes, exact search is fast enough


def search(text, fleet, warehouse, exact: ExactIndex, ivf: IVFIndex, k=10):
    found, vec_terms, filters = parse(text)
    if not found:
        raise ValueError("query names nothing searchable")
    q = embed(found, fleet.concepts)
    if not filters:
        return ivf.search(q, k, nprobe=16), {"plan": "ivf", "filters": {}}
    ids = warehouse.ids_where(filters)
    if len(ids) <= EXACT_BELOW:
        return exact.search(q, k, subset=ids), {"plan": "pre_filter_exact", "filters": filters, "matching": len(ids)}
    mask = np.zeros(len(fleet.emb), dtype=bool)
    mask[ids] = True
    got, probed = ivf.search_filtered(q, k, mask)
    return got, {"plan": "filtered_ivf", "filters": filters, "matching": len(ids), "lists_probed": probed}
