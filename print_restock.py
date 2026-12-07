import json
import sys

from shelf.detector import detect
from shelf.restock import restock

DATA = "data/shelves"
names = sys.argv[1:] or ["shelf_0251.jpg"]
planogram = json.load(open(f"{DATA}/planogram.json"))
labels = json.load(open(f"{DATA}/labels.json"))

for name in names:
    one_photo = {name: planogram[name]}
    mine = restock({name: detect(f"{DATA}/images/{name}")}, one_photo)
    true = restock({name: [{**o, "score": 1.0} for o in labels[name]]}, one_photo)

    print(f"\n{name}: restock list from my detections")
    for line in mine:
        print("  ", line)
    print(f"matches the true list: {mine == true} ({len(mine)} lines, true has {len(true)})")