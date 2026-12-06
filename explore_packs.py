import json

from shelf.classical import load_rgb, back_mask, find_shelf_rows, pack_blocks

name = "shelf_0001.jpg"
rgb = load_rgb(f"data/shelves/images/{name}")
mask = back_mask(rgb)
rows = find_shelf_rows(rgb)

for i, (y1, y2) in enumerate(rows[:2], start=1):
    print(f"shelf {i}: found packs (x1, x2, top):", pack_blocks(mask, y1, y2))
    print("   true packs:", [o["box"] for o in json.load(open("data/shelves/labels.json"))[name]
                             if o["label"] != "gap" and y1 <= (o["box"][1] + o["box"][3]) / 2 < y2])