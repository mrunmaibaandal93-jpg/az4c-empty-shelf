from pathlib import Path

import pytest

from shelf.detector import CLASSES, detect

IMAGE = Path(__file__).resolve().parent.parent / "data" / "shelves" / "images" / "shelf_0251.jpg"

pytestmark = pytest.mark.skipif(not IMAGE.exists(), reason="generate the data first")


@pytest.fixture(scope="module")
def detections():
    return detect(IMAGE)


def test_accepts_a_path_as_text():
    assert detect(str(IMAGE))


def test_labels_are_known_classes(detections):
    assert all(d["label"] in CLASSES for d in detections)


def test_scores_are_between_0_and_1(detections):
    assert all(0 <= d["score"] <= 1 for d in detections)


def test_boxes_are_valid_and_inside_the_photo(detections):
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        assert x1 < x2 and y1 < y2
        assert 0 <= x1 and 0 <= y1 and x2 <= 640 and y2 <= 480


def test_finds_packs_with_confidence(detections):
    packs = [d for d in detections if d["label"] != "gap" and d["score"] >= 0.5]
    assert len(packs) > 5