"""Unit tests for the evaluation, consensus and label-building code. No downloads or GPU needed.

Usage: python -m pytest tests
"""
import ast
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
CONSTANTS = {"SEED", "CLASSES", "NAMES", "LOW", "GRID"}


def load_definitions(*files):
    """The sources are notebook cells that download VOC when run, so load only functions and constants."""
    ns = {"np": np, "json": json, "random": random, "Counter": Counter, "Path": Path}
    for name in files:
        tree = ast.parse((SRC / name).read_text(encoding="utf-8"))
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                     or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in CONSTANTS)]
        exec(compile(tree, name, "exec"), ns)
    return ns


@pytest.fixture
def ns():
    return load_definitions("common.py", "experiments.py")


def obj(c, box, difficult=0):
    return {"c": c, "b": box, "d": difficult}


A, B, FAR = [0, 0, 10, 10], [20, 20, 30, 30], [50, 50, 60, 60]


def test_builtin_checks(ns):
    ns["self_test"]()
    ns["_check_noise"]()


def test_match_requires_same_class_and_image(ns):
    recs = [{"id": "a", "objs": [obj(0, A)]}, {"id": "b", "objs": []}]
    preds = {"a": [(1, 0.9, A)], "b": [(0, 0.8, A)], "unknown": [(0, 0.7, A)]}
    assert [f for _, f, _ in ns["match_class"](preds, recs, 0)[0]] == [0]
    assert ns["label_quality"]({"a": [(1, A)]}, recs) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_ap_is_nan_without_objects_and_zero_without_predictions(ns):
    assert np.isnan(ns["voc_ap"]([], 0))
    assert ns["voc_ap"]([], 3) == 0.0


def test_label_quality_ignores_difficult(ns):
    recs = [{"id": "a", "objs": [obj(0, A), obj(0, B, difficult=1)]}]
    assert ns["label_quality"]({"a": [(0, A), (0, B), (0, FAR)]}, recs) == {"precision": 0.5, "recall": 1.0, "f1": 0.667}


def test_best_threshold_separates_correct_from_wrong(ns):
    recs = [{"id": "a", "objs": [obj(0, A)]}]
    ev = ns["evaluate"]({"a": [(0, 0.8, A), (0, 0.3, FAR)]}, recs)
    assert 0.3 < ns["best_threshold"](ev) <= 0.8


def test_consensus_needs_class_overlap_and_both_thresholds(ns):
    a = {"i": [(0, 0.9, A), (1, 0.9, B), (2, 0.9, FAR)]}
    b = {"i": [(0, 0.5, [0, 0, 10, 8]), (3, 0.5, B), (2, 0.1, FAR)]}
    (c, score, box), = ns["consensus"](a, b, 0.45, 0.2)["i"]
    assert (c, score) == (0, pytest.approx(0.7))
    assert box == pytest.approx([0, 0, 10, 9])


def test_consensus_uses_each_box_once(ns):
    a = {"i": [(0, 0.9, A), (0, 0.8, [0, 0, 10, 9])]}
    assert len(ns["consensus"](a, {"i": [(0, 0.5, A)]}, 0.45, 0.2)["i"]) == 1


def test_consensus_report_counts_removed_and_retained(ns):
    recs = [{"id": "a", "objs": [obj(0, A), obj(0, B)]}]
    ev_a = ns["evaluate"]({"a": [(0, 0.9, A), (0, 0.8, B), (0, 0.7, FAR)]}, recs)
    ev_b = ns["evaluate"]({"a": [(0, 0.9, A)]}, recs)
    rep = ns["consensus_report"](ev_a, ev_b, ev_b, 0.5, 0.5)
    assert rep["elenen_yanlis_orani_gdinoya_gore"] == 1.0
    assert rep["korunan_dogru_orani"] == 0.5


@pytest.mark.parametrize("phrase, cls", [("dining", "diningtable"), ("TV monitor", "tvmonitor"),
                                         ("motorcycle", "motorbike"), ("zebra", None)])
def test_phrase_to_class(ns, phrase, cls):
    got = ns["phrase_to_class"](phrase)
    assert (None if got is None else ns["CLASSES"][got]) == cls


def test_drop_boxes_is_exact_and_reproducible(ns):
    labels = {str(i): [(0, A), (1, B)] for i in range(50)}
    first = ns["drop_boxes"](labels, 0.25)
    assert sum(map(len, first.values())) == 75
    assert first == ns["drop_boxes"](labels, 0.25)
    assert set(first) == set(labels)


def test_disagreement_counts_boxes_without_a_partner(ns):
    ns.update(train_ids=["same", "differ"], thr={"gdino": 0.45, "owlv2": 0.2},
              L={"gdino": {"same": [(0, 0.9, A)], "differ": [(0, 0.9, A)]},
                 "owlv2": {"same": [(0, 0.5, A)], "differ": [(1, 0.5, B), (2, 0.1, FAR)]}})
    assert ns["selection_scores"]("anlasmazlik") == {"same": 0, "differ": 2}


def test_published_splits_are_disjoint_and_nested():
    s = json.loads((SRC.parent / "results/01_pilot/splits.json").read_text())
    # VOC2007 and VOC2012 ids have different formats, so ids are unique across the pool
    assert not set(s["train"]) & set(s["val"])
    assert not set(s["test"]) & (set(s["train"]) | set(s["val"]))
    assert set(s["p5"]) < set(s["p10"]) < set(s["p25"]) < set(s["train"])
    assert (len(s["val"]), len(s["train"]), len(s["test"])) == (800, 15751, 4952)
