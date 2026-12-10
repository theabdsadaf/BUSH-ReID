"""Rank clean or masked tracklet embeddings using the MARS E100 filtering rule."""

import numpy as np


def score(embeddings, person_ids, camera_ids, query, gallery):
    """Rows must be unit-normalized. Indices refer to a common embedding table."""
    features = np.asarray(embeddings)
    pids, cams = np.asarray(person_ids), np.asarray(camera_ids)
    query, gallery = np.asarray(query), np.asarray(gallery)
    scores = []
    similarities = features[query] @ features[gallery].T
    for q, values in zip(query, similarities):
        order = gallery[np.argsort(-values, kind="stable")]
        valid = (pids[order] != -1) & (
            (pids[order] != pids[q]) | (cams[order] != cams[q])
        )
        hits = np.flatnonzero(pids[order[valid]] == pids[q])
        if hits.size:
            ap = (np.arange(1, hits.size + 1) / (hits + 1)).mean()
            scores.append((hits[0] < 1, hits[0] < 5, hits[0] < 10, ap))
    if not scores:
        raise ValueError("No valid query has a cross-camera positive")
    result = dict(
        zip(("rank1", "rank5", "rank10", "mAP"), 100 * np.mean(scores, axis=0))
    )
    return {**result, "valid_queries": len(scores)}
