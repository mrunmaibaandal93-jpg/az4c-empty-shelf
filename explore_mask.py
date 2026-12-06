from PIL import Image
import numpy as np

im = np.array(Image.open("data/shelves/images/shelf_0001.jpg").convert("RGB")).astype(int)
r, g, b = im[..., 0], im[..., 1], im[..., 2]

# pink back of the shelf: red highest, blue above green, green not tiny
pink = (r > g + 15) & (b > g + 3) & (r >= b - 10) & (g > 0.55 * r)

Image.fromarray((pink * 255).astype("uint8")).save("back_mask.png")
print("pink pixels:", pink.mean())