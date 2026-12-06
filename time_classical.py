import time

from shelf.classical import load_rgb, back_mask, find_shelf_rows, pack_blocks, gap_boxes

start = time.time()
for i in range(251, 301):
    rgb = load_rgb(f"data/shelves/images/shelf_{i:04d}.jpg")
    mask = back_mask(rgb)
    [gap_boxes(pack_blocks(mask, y1, y2), y2) for y1, y2 in find_shelf_rows(rgb)]
print(f"{(time.time() - start) / 50:.3f} s per photo")