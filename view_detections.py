import sys

from PIL import Image, ImageDraw

from shelf.detector import detect

name = sys.argv[1] if len(sys.argv) > 1 else "shelf_0251.jpg"
path = f"data/shelves/images/{name}"

img = Image.open(path).convert("RGB")
draw = ImageDraw.Draw(img)

for d in detect(path):
    if d["score"] < 0.5:  # only what counts as "found"
        continue
    colour = "red" if d["label"] == "gap" else "lime"
    draw.rectangle(d["box"], outline=colour, width=2)
    draw.text((d["box"][0] + 2, d["box"][1] + 2), f'{d["label"]} {d["score"]:.2f}', fill=colour)

img.save("detected.png")
img.show()