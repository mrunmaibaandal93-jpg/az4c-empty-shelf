import json
import time

from shelf.detector import detect
from shelf.restock import restock

DATA = "data/shelves"
labels = json.load(open(f"{DATA}/labels.json"))
planogram = json.load(open(f"{DATA}/planogram.json"))
names = sorted(labels)[250:]  # the last 50 photos, kept aside


def gaps_per_shelf(dets, shelves):
    return [
        sum(1 for d in dets
            if d["label"] == "gap" and d["score"] >= 0.5
            and s["y1"] <= (d["box"][1] + d["box"][3]) / 2 < s["y2"])
        for s in shelves
    ]


detect(f"{DATA}/images/{names[0]}")  # warm-up: loads the model

start = time.time()
pred = {n: detect(f"{DATA}/images/{n}") for n in names}
per_photo = (time.time() - start) / len(names)

true = {n: [{**o, "score": 1.0} for o in labels[n]] for n in names}
ok = total = 0
for n in names:
    shelves = planogram[n]["shelves"]
    for a, b in zip(gaps_per_shelf(pred[n], shelves), gaps_per_shelf(true[n], shelves)):
        ok += a == b
        total += 1

sub = {n: planogram[n] for n in names}
true_lines = restock(true, sub)
pred_lines = restock(pred, sub)
same = len(set(true_lines) & set(pred_lines))

print(f"time per photo: {per_photo:.2f} s on CPU")
print(f"gap count right on {ok}/{total} shelves ({100 * ok / total:.0f}%)")
print(f"restock lines matching the true list: {same}/{len(true_lines)}, extra wrong lines: {len(pred_lines) - same}")