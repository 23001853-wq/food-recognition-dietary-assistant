"""Adjudicate human pair evidence, keeping related captures distinct from copies."""

from collections import defaultdict
from itertools import combinations

COPY_LABELS = frozenset({"EXACT_COPY", "TRANSFORMED_COPY"})
DECISIONS = COPY_LABELS | {"SAME_INSTANCE", "INDEPENDENT_IMAGE", "UNCERTAIN"}


def candidate_scores(row):
    """Read (image_id, similarity) pairs from current records or archived two-item lists."""
    return [
        (item["image_id"], item["similarity"]) if isinstance(item, dict) else tuple(item)
        for item in row["candidates"]
    ]


def reconcile(expected, submissions):
    """Reject foreign pairs, duplicate votes and missing identity. Leave conflicts unresolved."""
    pairs = {tuple(sorted(p)) for p in expected}
    votes = defaultdict(dict)
    for submission in submissions:
        for record in submission:
            pair = tuple(sorted((record["left"], record["right"])))
            author = record["author"].strip()
            decision = record["label"]
            if (
                pair not in pairs
                or pair[0] == pair[1]
                or not author
                or author in votes[pair]
                or decision not in DECISIONS | {""}
            ):
                raise ValueError("Invalid pair review")
            votes[pair][author] = decision
    return {
        pair: next(iter(choices))
        if len(choices) == 1 and choices <= DECISIONS - {"UNCERTAIN"}
        else "pending"
        for pair in sorted(pairs)
        for choices in [set(votes[pair].values())]
    }


def copy_groups(decisions):
    """Require direct evidence for every pair before proposing a duplicate group."""
    graph = defaultdict(set)
    for (a, b), value in decisions.items():
        if value in COPY_LABELS:
            graph[a].add(b)
            graph[b].add(a)
    groups = {tuple(sorted(neighbors | {key})) for key, neighbors in graph.items()}
    if any(
        decisions.get(pair) not in COPY_LABELS
        for group in groups
        for pair in combinations(group, 2)
    ):
        raise ValueError("Incomplete or conflicting copy clique")
    return sorted(groups)
