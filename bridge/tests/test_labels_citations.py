"""Every `repo:path:line` citation in docs/LABELS.md is the line of an anchor that
bridge/scripts/labels_citations.py finds in the installed code at the pinned commit."""

from __future__ import annotations

import pytest

from bridge.scripts import labels_citations as lc


@pytest.fixture(scope="module")
def resolved():
    res = lc.resolve()
    missing = [r for r, v in res["repos"].items() if not v["ok"]]
    if missing:
        pytest.skip(f"checkouts not installed or not at the pinned commit: {missing}")
    return res


def test_every_anchor_resolves(resolved):
    assert resolved["errors"] == []


def test_labels_md_citations_are_anchored(resolved):
    out = lc.check_labels(resolved)
    assert out["citations"] > 100
    assert out["unverified"] == []


def test_unanchored_citation_is_caught(resolved):
    out = lc.check_labels(resolved, text="see `openpi:examples/droid/main.py:1` and `lap:scripts/real_robot/shared.py:53`")
    assert out["unverified"] == ["openpi:examples/droid/main.py:1"]
