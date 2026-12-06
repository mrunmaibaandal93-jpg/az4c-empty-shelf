from PIL import Image
import numpy as np

im = np.array(Image.open("data/shelves/images/shelf_0001.jpg").convert("RGB")).astype(int)
r, g, b = im[..., 0], im[..., 1], im[..., 2]

# grey ledge: low colour saturation, mid brightness
grey = ((im.max(axis=2) - im.min(axis=2)) < 30) & (im.mean(axis=2) > 50) & (im.mean(axis=2) < 200)
frac = grey.mean(axis=1)

in_run, start = False, 0
for y, f in enumerate(frac):
    if f > 0.5 and not in_run:
        in_run, start = True, y
    elif f <= 0.5 and in_run:
        in_run = False
        print(f"grey band: y {start} to {y - 1}")
if in_run:
    print(f"grey band: y {start} to {len(frac) - 1}")

print("last rows:", [round(float(f), 2) for f in frac[455:480:3]])