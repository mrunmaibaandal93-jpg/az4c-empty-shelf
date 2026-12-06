import json

from shelf.classical import load_rgb, back_mask, find_shelf_rows, empty_runs

name = "shelf_0001.jpg"
rgb = load_rgb(f"data/shelves/images/{name}")
mask = back_mask(rgb)

for i, (y1, y2) in enumerate(find_shelf_rows(rgb), start=1):
    print(f"shelf {i}: y {y1}-{y2}, empty runs {empty_runs(mask, y1, y2)}")

labels = json.load(open("data/shelves/labels.json"))
print("true gaps:")
for o in labels[name]:
    if o["label"] == "gap":
        print(o["box"])