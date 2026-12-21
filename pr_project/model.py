from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageFilter

CLASSES = ["Apple", "Banana", "Orange"]
DIRS = [(0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1)]


# 1) Data acquisition
def acquire(file):
    return ImageOps.exif_transpose(Image.open(file)).convert("RGB")


# 2) Preprocessing: resize without distortion + median filter
def preprocess(img, size=128):
    img = ImageOps.pad(img, (size, size), color=img.getpixel((0, 0)))
    return np.array(img.filter(ImageFilter.MedianFilter(3)))


def largest_region(mask):
    seen, best = np.zeros(mask.shape, bool), []
    for start in zip(*np.nonzero(mask)):
        if seen[start]:
            continue
        seen[start] = True
        stack, region = [start], []
        while stack:
            r, c = stack.pop()
            region.append((r, c))
            for dr, dc in DIRS:
                p = (r + dr, c + dc)
                if 0 <= p[0] < mask.shape[0] and 0 <= p[1] < mask.shape[1] and mask[p] and not seen[p]:
                    seen[p] = True
                    stack.append(p)
        if len(region) > len(best):
            best = region
    out = np.zeros(mask.shape, np.uint8)
    for p in best:
        out[p] = 1
    return out


# 3) Segmentation: K-means (k=2) + morphology + largest object
def segment(img):
    px = img.reshape(-1, 3).astype(float)
    order = np.argsort(px.sum(1))
    centers = px[[order[len(px) // 10], order[-len(px) // 10]]]
    for _ in range(15):
        labels = np.argmin(np.linalg.norm(px[:, None] - centers[None], axis=2), axis=1)
        centers = np.array([px[labels == i].mean(0) if (labels == i).any() else centers[i] for i in range(2)])
    lab = labels.reshape(img.shape[:2])
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    mask = (lab != np.bincount(border).argmax()).astype(np.uint8) * 255
    m = Image.fromarray(mask).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    mask = largest_region(np.array(m) > 0)
    # fill holes: anything not connected to the frame belongs to the fruit
    outside = largest_region(np.pad(1 - mask, 1, constant_values=1))[1:-1, 1:-1]
    return 1 - outside


# 4a) Chain code
def chain_code(mask):
    r, c = np.nonzero(mask)
    start = cur = (r[0], c[0])
    d, code = 7, []
    while len(code) < 4 * mask.size:
        s = (d + 7) % 8 if d % 2 == 0 else (d + 6) % 8
        for k in range(8):
            nd = (s + k) % 8
            nr, nc = cur[0] + DIRS[nd][0], cur[1] + DIRS[nd][1]
            if 0 <= nr < mask.shape[0] and 0 <= nc < mask.shape[1] and mask[nr, nc]:
                break
        else:
            break
        code.append(nd)
        cur, d = (nr, nc), nd
        if cur == start:
            break
    return code


# 4b) Quad tree: depth of every leaf block
def quad_tree(g, depth=0):
    if len(g) <= 4 or g.std() < 12:
        return [depth]
    h = len(g) // 2
    return [x for part in (g[:h, :h], g[:h, h:], g[h:, :h], g[h:, h:]) for x in quad_tree(part, depth + 1)]


# 4c) GLCM on fruit pixels only
def glcm(g, mask):
    q = (g // 16).astype(int)
    both = (mask[:, :-1] & mask[:, 1:]).astype(bool)
    m = np.zeros((16, 16))
    np.add.at(m, (q[:, :-1][both], q[:, 1:][both]), 1)
    p = (m + m.T) / max(2 * m.sum(), 1)
    i, j = np.indices(p.shape)
    return [(p * (i - j) ** 2).sum(), (p / (1 + (i - j) ** 2)).sum(), -(p[p > 0] * np.log(p[p > 0])).sum()]


# 4) Feature extraction: color, shape, texture
def extract(file):
    img = preprocess(acquire(file))
    mask = segment(img)
    if mask.sum() < 200:
        return None
    # crop around the fruit, so its size inside the photo does not matter
    rows, cols = np.nonzero(mask)
    box = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    side = max(box[0].stop - box[0].start, box[1].stop - box[1].start) + 8
    fit = lambda a, how: np.array(ImageOps.pad(Image.fromarray(a), (128, 128), method=how) if a.ndim == 2
                                  else ImageOps.pad(Image.fromarray(a), (128, 128), method=how, color="white"))
    cut = np.where(mask[box][..., None] == 1, img[box], 255).astype(np.uint8)
    mask = (fit(np.pad(mask[box] * 255, (side - max(mask[box].shape)) // 2).astype(np.uint8),
                Image.NEAREST) > 0).astype(np.uint8)
    img = fit(np.array(ImageOps.expand(Image.fromarray(cut), (side - max(cut.shape[:2])) // 2, "white")),
              Image.BILINEAR)
    hsv = np.array(Image.fromarray(img).convert("HSV"))[mask == 1]
    hue = hsv[hsv[:, 1] > 60, 0]
    hist = np.histogram(hue, bins=16, range=(0, 256))[0] / max(len(hue), 1)
    perim = sum(1 if d % 2 == 0 else 2 ** 0.5 for d in chain_code(mask))
    circ = min(4 * np.pi * mask.sum() / max(perim, 1) ** 2, 1)
    rows, cols = np.nonzero(mask)
    pts = np.cov(np.vstack([rows, cols]))
    low, high = np.linalg.eigvalsh(pts)
    elong = (low / high) ** 0.5
    g = img @ [0.299, 0.587, 0.114]
    leaves = quad_tree(np.where(mask, g, 255))
    texture = glcm(g, mask)
    # fixed scales keep every group comparable; color has the largest weight
    return np.array([*(2 * hist), circ, elong,
                     texture[0] / 10, texture[1] / 2, texture[2] / 10,
                     len(leaves) / 2000, np.mean(leaves) / 20])


def load_dataset(root="data"):
    X, y = [], []
    for label in CLASSES + ["Other"]:
        for path in sorted(Path(root, label).glob("*")):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                f = extract(path)
                if f is not None:
                    X.append(f)
                    y.append(label)
    return np.array(X), np.array(y)


# rejection threshold, learned from the training images
def threshold(X, y):
    near = []
    for i in range(len(X)):
        same = (y == y[i]) & (np.arange(len(X)) != i)
        if y[i] != "Other" and same.any():
            near.append(np.linalg.norm(X[same] - X[i], axis=1).min())
    return max(1.2 * np.percentile(near, 95), 0.35) if near else 0.6


# 5) Classification (KNN) and 6) Decision
def decide(f, X, y, limit, k=5):
    if f is None:
        return "Unknown", 0.0
    dist = np.linalg.norm(X - f, axis=1)
    idx = np.argsort(dist)[:k]
    votes = {}
    for i in idx:
        votes[y[i]] = votes.get(y[i], 0) + 1 / (dist[i] + 1e-6)
    label = max(votes, key=votes.get)
    share = votes[label] / sum(votes.values())
    if label == "Other" or dist[idx[0]] > limit or share < 0.6:
        return "Unknown", 0.0
    return str(label), 100 * share
