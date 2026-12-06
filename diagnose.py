import json

from shelf.classical import load_rgb, back_mask, find_shelf_rows, pack_blocks, gap_boxes
from PIL import Image
import numpy as np

labels = json.load(open("data/shelves/labels.json"))
planogram = json.load(open("data/shelves/planogram.json"))
names = sorted(labels)[250:]

rows = []
for name in names:
    rgb = load_rgb(f"data/shelves/images/{name}")
    mask = back_mask(rgb)
    found_rows = find_shelf_rows(rgb)
    true_rows = len(planogram[name]["shelves"])
    n_true = sum(o["label"] == "gap" for o in labels[name])
    n_pred = sum(len(gap_boxes(pack_blocks(mask, y1, y2), y2)) for y1, y2 in found_rows)
    rows.append((n_true - n_pred, name, len(found_rows), true_rows, n_true, n_pred, round(mask.mean(), 2)))

rows.sort(reverse=True)
print("worst 8 photos: (missing, name, rows found, rows true, true gaps, predicted gaps, pink share)")
for r in rows[:8]:
    print(r)
print("best 3:")
for r in rows[-3:]:
    print(r)

# save the mask of the worst photo to look at
worst = rows[0][1]
rgb = load_rgb(f"data/shelves/images/{worst}")
Image.fromarray((back_mask(rgb) * 255).astype("uint8")).save("worst_mask.png")
print("worst photo:", worst)