import json

from shelf.classical import load_rgb, back_mask, find_shelf_rows, pack_blocks, gap_boxes


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0


labels = json.load(open("data/shelves/labels.json"))
planogram = json.load(open("data/shelves/planogram.json"))
names = sorted(labels)[250:]  # the last 50 photos, kept aside

tp = fp = fn = 0
shelves_ok = shelves_total = 0
for name in names:
    rgb = load_rgb(f"data/shelves/images/{name}")
    mask = back_mask(rgb)
    true_gaps = [o["box"] for o in labels[name] if o["label"] == "gap"]
    shelves_total += len(planogram[name]["shelves"])

    found_true = 0
    for y1, y2 in find_shelf_rows(rgb):
        pred = gap_boxes(pack_blocks(mask, y1, y2), y2)
        true = [b for b in true_gaps if y1 <= (b[1] + b[3]) / 2 < y2]
        used = set()
        for p in pred:
            best = max(((iou(p, t), j) for j, t in enumerate(true) if j not in used), default=(0, None))
            if best[0] >= 0.5:
                tp += 1
                used.add(best[1])
            else:
                fp += 1
        fn += len(true) - len(used)
        found_true += len(true)
        shelves_ok += len(pred) == len(true)
    fn += len(true_gaps) - found_true   # gaps on shelves we never found

print(f"gaps found right: {tp}, wrong: {fp}, missed: {fn}")
print(f"precision {tp / max(1, tp + fp):.2f}, recall {tp / max(1, tp + fn):.2f}")
print(f"gap count right on {shelves_ok}/{shelves_total} shelves ({100 * shelves_ok / shelves_total:.0f}%)")