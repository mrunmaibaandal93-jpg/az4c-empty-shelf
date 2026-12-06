"""Part B: turn the detections into a restock list the store team can act on."""
from __future__ import annotations

MIN_SCORE = 0.5


def _is_found_gap(det: dict) -> bool:
    return det["label"] == "gap" and det["score"] >= MIN_SCORE


def _centre(box: list[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def _gaps_in_section(centres, shelf, section) -> int:
    return sum(
        1
        for cx, cy in centres
        if shelf["y1"] <= cy < shelf["y2"] and section["x1"] <= cx < section["x2"]
    )


def _line(location: str, shelf_no: int, count: int, product: str) -> str:
    word = "gap" if count == 1 else "gaps"
    return f"{location}, shelf {shelf_no}: {count} {word}, restock {product}"



def restock(detections_by_image: dict[str, list[dict]], planogram: dict[str, dict]) -> list[str]:
    """The restock list for a set of shelf photos.

    detections_by_image: {"shelf_0001.jpg": [what detect() returned for that photo], ...}
    planogram: as in data/shelves/planogram.json:
        {"shelf_0001.jpg": {"location": "Aisle 1, bay 1", "shelves": [
            {"shelf": 1, "y1": 11, "y2": 113, "sections": [{"x1": 0, "x2": 210, "product": "Cereal"}, ...]},
            ...]}}

    Count the gaps: detections with label "gap" and score >= 0.5. A gap belongs to the shelf where
    y1 <= the centre y of its box < y2, and to the section where x1 <= the centre x of its box < x2.
    For every section with at least one gap, write one line:
        "Aisle 1, bay 1, shelf 2: 3 gaps, restock Biscuits"     ("1 gap" when there is only one)
    Lines go photo by photo in planogram order, then shelf 1 (the top) first, then sections left to right.
    """
    lines = []
    for image_name, info in planogram.items():
        detections = detections_by_image.get(image_name, [])
        centres = [_centre(d["box"]) for d in detections if _is_found_gap(d)]
        for shelf in info["shelves"]:
            for section in shelf["sections"]:
                count = _gaps_in_section(centres, shelf, section)
                if count:
                    lines.append(_line(info["location"], shelf["shelf"], count, section["product"]))
    return lines
