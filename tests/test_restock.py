import json
from pathlib import Path

import pytest

from shelf.restock import restock

PLANOGRAM = {
    "a.jpg": {
        "location": "Aisle 1, bay 1",
        "shelves": [
            {"shelf": 1, "y1": 0, "y2": 100,
             "sections": [{"x1": 0, "x2": 300, "product": "Tea"},
                          {"x1": 300, "x2": 640, "product": "Soap"}]},
            {"shelf": 2, "y1": 100, "y2": 200,
             "sections": [{"x1": 0, "x2": 640, "product": "Juice"}]},
        ],
    }
}


def gap(box, score=0.9):
    return {"label": "gap", "box": box, "score": score}


def test_one_gap_uses_singular():
    dets = {"a.jpg": [gap([10, 10, 50, 50])]}
    assert restock(dets, PLANOGRAM) == ["Aisle 1, bay 1, shelf 1: 1 gap, restock Tea"]


def test_two_gaps_use_plural():
    dets = {"a.jpg": [gap([10, 10, 50, 50]), gap([60, 10, 100, 50])]}
    assert restock(dets, PLANOGRAM) == ["Aisle 1, bay 1, shelf 1: 2 gaps, restock Tea"]


def test_low_score_and_products_are_ignored():
    dets = {"a.jpg": [gap([10, 10, 50, 50], score=0.4),
                      {"label": "Tea", "box": [10, 10, 50, 50], "score": 0.99}]}
    assert restock(dets, PLANOGRAM) == []


def test_centre_on_boundary_goes_to_next_shelf():
    # centre y = 100 is not < y2 of shelf 1, so it belongs to shelf 2
    dets = {"a.jpg": [gap([10, 90, 50, 110])]}
    assert restock(dets, PLANOGRAM) == ["Aisle 1, bay 1, shelf 2: 1 gap, restock Juice"]


def test_order_is_shelf_then_left_to_right():
    dets = {"a.jpg": [gap([400, 150, 450, 180]), gap([400, 10, 450, 50]), gap([10, 10, 50, 50])]}
    assert restock(dets, PLANOGRAM) == [
        "Aisle 1, bay 1, shelf 1: 1 gap, restock Tea",
        "Aisle 1, bay 1, shelf 1: 1 gap, restock Soap",
        "Aisle 1, bay 1, shelf 2: 1 gap, restock Juice",
    ]


DATA = Path(__file__).resolve().parent.parent / "data" / "shelves"


@pytest.mark.skipif(not (DATA / "restock.txt").exists(), reason="generate the data first")
def test_true_boxes_reproduce_restock_txt():
    labels = json.loads((DATA / "labels.json").read_text())
    planogram = json.loads((DATA / "planogram.json").read_text())
    dets = {name: [{**o, "score": 1.0} for o in objs] for name, objs in labels.items()}
    expected = (DATA / "restock.txt").read_text().splitlines()
    assert restock(dets, planogram) == expected