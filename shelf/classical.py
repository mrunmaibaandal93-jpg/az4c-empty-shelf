"""Classical computer vision helpers: shelf rows and empty stretches."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def load_rgb(image_path) -> np.ndarray:
    return np.array(Image.open(image_path).convert("RGB")).astype(int)


def _wall_colour(rgb: np.ndarray) -> np.ndarray:
    """Average RGB of the most common colour in the photo: the shelf back."""
    levels = (rgb // 16).reshape(-1, 3)
    codes = levels[:, 0] * 256 + levels[:, 1] * 16 + levels[:, 2]
    common = np.bincount(codes).argmax()
    return rgb.reshape(-1, 3)[codes == common].mean(axis=0)


def _chroma(rgb: np.ndarray) -> np.ndarray:
    """Colour with the brightness removed, so a shadow keeps the same value."""
    return rgb / (rgb.sum(axis=-1, keepdims=True) + 1e-6)


def back_mask(rgb: np.ndarray) -> np.ndarray:
    """True where a pixel has the shelf-back colour of THIS photo (lit or in shadow)."""
    bg = _wall_colour(rgb)
    k = (rgb @ bg) / (bg @ bg)
    residual = np.linalg.norm(rgb - k[..., None] * bg, axis=2) / np.linalg.norm(bg)
    return (residual < 0.12) & (k > 0.55) & (k < 1.2)


def _smooth(rgb: np.ndarray, radius: float = 2) -> np.ndarray:
    """Blur away noise and JPEG blocks before judging colours."""
    img = Image.fromarray(rgb.clip(0, 255).astype("uint8")).filter(ImageFilter.GaussianBlur(radius))
    return np.array(img).astype(int)


def find_shelf_rows(rgb: np.ndarray, min_band: int = 6, tol: float = 0.06,
                    wall_gap: float = 0.03) -> list[tuple[int, int]]:
    """(y1, y2) of each shelf, found from the ledges between them.

    A ledge row is lit, one single colour across most of the photo, and that
    colour differs from the shelf-back colour (compared as chromaticity, so a
    shadow on the wall is not mistaken for a ledge).
    """
    smooth = _smooth(rgb)
    wall_rgb = _wall_colour(smooth)
    wall = _chroma(wall_rgb)
    chroma = _chroma(smooth)

    row_colour = np.median(chroma, axis=1)
    differs_from_wall = np.abs(row_colour - wall).max(axis=1) > wall_gap
    one_colour = (np.abs(chroma - row_colour[:, None, :]).max(axis=2) < tol).mean(axis=1) > 0.7
    lit = np.median(smooth.mean(axis=2), axis=1) > 0.4 * wall_rgb.mean()
    is_ledge = differs_from_wall & one_colour & lit

    bands, start = [], None
    for y, flag in enumerate(is_ledge):
        if flag and start is None:
            start = y
        elif not flag and start is not None:
            if y - start >= min_band:
                bands.append((start, y - 1))
            start = None
    if start is not None and len(is_ledge) - start >= min_band:
        bands.append((start, len(is_ledge) - 1))

    return [(prev_end - 1, next_start - 1)
            for (_, prev_end), (next_start, _) in zip(bands, bands[1:])]


def empty_runs(mask: np.ndarray, y1: int, y2: int,
               strip: int = 10, min_width: int = 15, min_pink: float = 0.8):
    """(x1, x2) stretches on one shelf where no pack stands.

    Packs always stand on the ledge, so a column is empty when the strip
    just above the ledge is mostly shelf-back pink.
    """
    bottom = mask[y2 - strip:y2, :]
    empty = bottom.mean(axis=0) >= min_pink

    runs, start = [], None
    for x, is_empty in enumerate(empty):
        if is_empty and start is None:
            start = x
        elif not is_empty and start is not None:
            if x - start >= min_width:
                runs.append((start, x))
            start = None
    if start is not None and len(empty) - start >= min_width:
        runs.append((start, len(empty)))
    return runs

def pack_blocks(mask: np.ndarray, y1: int, y2: int, strip: int = 10, min_width: int = 10):
    """(x1, x2, top_y) for each pack standing on one shelf."""
    bottom = mask[y2 - strip:y2, :]
    solid = bottom.mean(axis=0) < 0.5  # not shelf-back pink, so a pack

    spans, start = [], None
    for x, is_pack in enumerate(solid):
        if is_pack and start is None:
            start = x
        elif not is_pack and start is not None:
            if x - start >= min_width:
                spans.append((start, x))
            start = None
    if start is not None and len(solid) - start >= min_width:
        spans.append((start, len(solid)))

    blocks = []
    for x1, x2 in spans:
        margin = (x2 - x1) // 4
        band = mask[y1:y2, x1 + margin:x2 - margin]
        pink_rows = band.mean(axis=1) >= 0.5
        top = y2
        for offset in range(len(pink_rows) - 1, -1, -1):  # walk up from the ledge
            if pink_rows[offset]:
                break
            top = y1 + offset
        blocks.append((x1, x2, top))
    return blocks

SPACING = 7  # pixels between two facings


def _fit(avail: float, width: float) -> tuple[float, int]:
    """How many facings of this width fit in the space, and how badly they miss."""
    n = max(1, round((avail + SPACING) / (width + SPACING)))
    error = abs(avail - (n * width + (n - 1) * SPACING))
    return error, n


def gap_boxes(blocks, y2: int, image_width: int = 640) -> list[list[int]]:
    """Gap boxes [x1, y1, x2, y2] on one shelf, sized like the packs beside them."""
    gaps = []
    for i in range(len(blocks) + 1):
        left = blocks[i - 1] if i > 0 else None
        right = blocks[i] if i < len(blocks) else None
        lo = (left[1] if left else 1) + 4
        hi = (right[0] if right else image_width - 1) - 5
        avail = hi - lo

        best = None
        for neighbour in (left, right):
            if neighbour is None:
                continue
            width = neighbour[1] - neighbour[0] - 1
            if avail < 0.6 * width:
                continue
            error, n = _fit(avail, width)
            if best is None or error < best[0]:
                best = (error, n, width, neighbour[2])
        if best is None:
            continue

        _, n, width, top = best
        used = n * width + (n - 1) * SPACING
        x = lo + (avail - used) / 2
        for _ in range(n):
            gaps.append([round(x), top, round(x + width), y2])
            x += width + SPACING
    return gaps