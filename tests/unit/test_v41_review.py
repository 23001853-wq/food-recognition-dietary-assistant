"""Exercise duplicate review safeguards without trusting a similarity threshold."""

import pytest

from food_assistant.v41.review import copy_groups, reconcile


def test_chain():
    """Block transitive copies without direct evidence."""
    decisions = {("a", "b"): "EXACT_COPY", ("b", "c"): "EXACT_COPY"}
    with pytest.raises(ValueError):
        copy_groups(decisions)
    decisions[("a", "c")] = "EXACT_COPY"
    decisions[("a", "d")] = "SAME_INSTANCE"
    assert copy_groups(decisions) == [("a", "b", "c")]


def test_conflict():
    """Disagreement or missing human input never authorizes exclusion."""
    pairs = [("a", "b"), ("b", "c")]
    vote = dict(left="a", right="b", author="one", label="EXACT_COPY")
    other = dict(vote, author="two", label="INDEPENDENT_IMAGE")
    assert set(reconcile(pairs, [[vote], [other]]).values()) == {"pending"}
    with pytest.raises(ValueError):
        reconcile(pairs, [[vote, vote]])
    with pytest.raises(ValueError):
        reconcile(pairs, [[dict(vote, right="test")]])
