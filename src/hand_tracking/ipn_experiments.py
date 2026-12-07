"""Utilities for aligning paired landmark-source sample manifests."""

def common_sample_ids(*row_groups):
    """Return the sorted clip-ID intersection and reject malformed manifests."""
    if len(row_groups) < 2:
        raise ValueError("At least two sample manifests are required.")
    groups = []
    for rows in row_groups:
        ids = [row.get("clip_id") for row in rows]
        if any(not isinstance(value, str) or not value for value in ids):
            raise ValueError("Sample manifests must contain non-empty clip IDs.")
        if len(set(ids)) != len(ids):
            raise ValueError("Sample manifest contains duplicate clip IDs.")
        groups.append(set(ids))
    result = sorted(set.intersection(*groups))
    if not result:
        raise ValueError("Source manifests have no common sample IDs.")
    return result

