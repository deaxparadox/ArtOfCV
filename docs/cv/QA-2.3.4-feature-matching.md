# 2.3.4 Feature Matching: Brute-Force and FLANN

Part of [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md), section 2.3 Feature Detection and Description. It uses the descriptors of [2.3.2](QA-2.3.2-sift.md) and the binary descriptors of [2.3.3](QA-2.3.3-surf-orb-fast.md), and it finishes the ratio test that both pages used before explaining it.

A dock worker photographs a label, and the app has to say *which* of 400 known labels it is. The pieces are all in place: each stored label has a few hundred SIFT descriptors, 89,117 in total, and the new photo (shrunk, rotated and noisy, as in 2.3.2) has 314 of its own. What remains is the act of matching: pair each descriptor of the new photo with the descriptor it most resembles in the database, and let the pairs vote.

Two separate questions hide in that sentence. *Which pairs deserve to be believed?* A nearest neighbor always exists, even when the true counterpart is not in the database at all, and a false pair is worse than no pair. And *how do we find the nearest neighbor quickly* when the database holds tens of thousands of 128-number vectors? The first question has an answer that costs nothing; the second is a research field of its own.

## 2.3.4.1 Brute force: compare everything with everything

The direct method computes the distance from each query descriptor to every database descriptor and keeps the smallest two (we will see shortly why two). With 314 queries, 89,117 database descriptors and 128 numbers each, the arithmetic is 314 x 89,117 x 128, about 3.6 billion multiply-adds. That sounds like a lot but is the kind of thing a modern CPU does well, if the work is arranged as matrix multiplication, which libraries run in highly optimized form. The arrangement comes from an identity: the squared distance between vectors `a` and `b` is `|a|^2 + |b|^2 - 2 a.b`, where `.` is the dot product. Check it by hand with `a = (1, 2)` and `b = (4, 6)`: the direct squared distance is 3^2 + 4^2 = 25, and the identity gives 5 + 52 - 2 x 16 = 25. For all pairs at once, the dot products `a.b` are one matrix product `queries @ database.T`, and the squared lengths are added as a column and a row:

```python
def two_nearest(queries, database):
    sq = (queries ** 2).sum(1)[:, None] + (database ** 2).sum(1)[None, :] - 2 * queries @ database.T
    idx = np.argpartition(sq, 1, axis=1)[:, :2]
    rows = np.arange(len(queries))[:, None]
    idx = idx[rows, np.argsort(sq[rows, idx], axis=1)]
    return idx, np.sqrt(np.maximum(sq[rows, idx], 0))
```

`sq` is the table of squared distances, one row per query. `np.argpartition(sq, 1, axis=1)` pushes the two smallest entries of each row to the front without sorting the rest, which is cheaper than a full sort, and the next line orders those two. The final `np.maximum(..., 0)` matters: subtracting nearly equal numbers can leave a tiny negative value through rounding, and the square root of that would be an error. For binary descriptors the same idea holds with Hamming distance (2.3.3) in place of the identity; OpenCV's brute-force matcher takes `NORM_L2` for float descriptors and `NORM_HAMMING` for binary ones. On this database OpenCV's brute-force matcher takes about 670 ms for the 314 queries on this machine (a median of three runs, and it varies).

## 2.3.4.2 Which matches to believe

Keep a mental picture of what happens at a query descriptor whose true counterpart exists. The counterpart is a view of the same physical spot, so its descriptor is close, and every other descriptor is unrelated, hence far. Now imagine the true counterpart does not exist (the feature fell outside the other photo, or was not detected there). The nearest neighbor is then merely the least unrelated one, and it is close to a random pick. Nothing in "the nearest neighbor" tells the two situations apart.

To measure how well different rules separate them, we need to know the truth. The second photo is the first one scaled to 60%, rotated by 25 degrees and noised, so the position of every keypoint is known, as in 2.3.2. A match is right if the matched keypoint is where the transformation says it should be (within its scale). With OpenCV's SIFT on the test scene:

```text
A has 249 keypoints, B has 314; 154 of A's keypoints have a true counterpart in B
nearest neighbor is the right one for 145 of 249 (the rest are false matches)
```

Taking every nearest neighbor would give 145 right matches and 104 wrong ones, a 42% error rate. A first filter is a **distance threshold**: accept a match only if the distance is below a limit.

```text
distance < 150: kept 123 (119 right,  4 false)
distance < 250: kept 162 (141 right, 21 false)
distance < 350: kept 213 (144 right, 69 false)
```

It works, but the limit is a compromise: a tight one loses right matches and a loose one lets false ones in, and no one limit suits every descriptor, since a feature from a repetitive pattern has many near neighbors while a distinctive one has none.

The better question compares the nearest neighbor with the *second* nearest. If the nearest is a true counterpart, the second is an unrelated descriptor and noticeably farther; if neither is a true counterpart, both are unrelated and about equally far. So take the **ratio** `nearest distance / second-nearest distance`, a number from 0 to 1. Right matches should have a small ratio and false ones a ratio near 1. This is the **ratio test**, which Lowe proposed for SIFT, and the measured distribution is as hoped (each column counts matches with the ratio in that bin of width 0.1):

```text
median distance ratio: right matches 0.30, false matches 0.95
ratio bin    :  0.0  0.1  0.2  0.3  0.4  0.5  0.6  0.7  0.8  0.9
right matches:    4   39   29   32   17   10    2    8    1    3
false matches:    0    0    0    0    0    0    2    9   17   76
```

Right matches pile up below 0.5, false ones above 0.8, and the overlap is small. Choosing a cutoff `tau` and keeping matches below it gives:

```text
ratio < 0.6: kept 131 (131 right,  0 false): 100% of the false matches removed, 10% of the right ones lost
ratio < 0.7: kept 135 (133 right,  2 false):  98% of the false matches removed,  8% of the right ones lost
ratio < 0.8: kept 152 (141 right, 11 false):  89% of the false matches removed,  3% of the right ones lost
ratio < 0.9: kept 170 (142 right, 28 false):  73% of the false matches removed,  2% of the right ones lost
ratio < 1.0: kept 249 (145 right, 104 false):   0% of the false matches removed,  0% of the right ones lost
```

Lowe reports that rejecting all matches with a ratio above 0.8 "eliminates 90% of the false matches while discarding less than 5% of the correct matches", measured on his own data; here it removes 89% and loses 3%, in close agreement. To keep roughly the same 141 right matches, the distance threshold needed 250 and admitted 21 false ones, against 11 for the ratio test: better, but the gap is moderate on this scene. A third idea, the **cross-check**, accepts a pair only if each descriptor is the other's nearest neighbor. It is simple and costs a second search, and here it keeps 163 matches with 26 false, less selective than the ratio test, while combining the two is the cleanest:

```text
cross-check only: kept 163 (137 right, 26 false)
ratio < 0.8 and cross-check: kept 142 (135 right, 7 false)
```

Which cutoff to use depends on what consumes the matches. The robust fitting of RANSAC (2.3.5) tolerates a fair share of wrong matches, so 0.8 is a reasonable default, while a method that cannot tolerate any should lower it and accept losing right matches.

## 2.3.4.3 Searching a large database

For the label-identification task, matching all 314 queries against 89,117 descriptors by brute force is fine, but a catalogue ten or a hundred times bigger is not. Can a data structure skip most of the database? In one dimension, yes: keep the numbers sorted and binary-search. In more dimensions the analogue is the **k-d tree**: split the points in two by a value along one coordinate (we choose the coordinate with the greatest spread, and split at the median), then split each half the same way, down to small groups of 16 points, the leaves. To find a query's nearest neighbor, walk down to its leaf, compute distances to the points there, and then back up: a branch on the other side of a splitting plane can be skipped if the plane itself is farther from the query than the best distance found so far.

```python
def build_tree(ids, X, leaf=16):
    node = Node()
    if len(ids) <= leaf:
        node.leaf, node.ids = True, ids
        return node
    pts = X[ids]
    dim = int(np.argmax(pts.var(axis=0)))
    cut = np.median(pts[:, dim])
    left, right = ids[pts[:, dim] < cut], ids[pts[:, dim] >= cut]
    if len(left) == 0 or len(right) == 0:
        node.leaf, node.ids = True, ids
        return node
    node.leaf, node.dim, node.cut = False, dim, cut
    node.left, node.right = build_tree(left, X, leaf), build_tree(right, X, leaf)
    return node
```

(`Node` is an empty class used as a record.) The skipping rule is where the trouble lies. How much of the data does an *exact* search have to look at? Measured on random points, with a tree built over 20,000 points per case:

```text
random points in   2 dimensions: exact search examines   0.1% of them
random points in   8 dimensions: exact search examines  14.2% of them
random points in  32 dimensions: exact search examines 100.0% of them
random points in 128 dimensions: exact search examines 100.0% of them
exact kd-tree search on SIFT descriptors examines 94% of the database
```

In two dimensions the tree is excellent, at 8 it already examines a seventh of the points, and from 32 up it examines everything: no better than brute force, plus the overhead of the tree. Real SIFT descriptors behave the same way (94%). Lowe states the same finding for SIFT: k-d trees "provide no speedup over exhaustive search for more than about 10 dimensional spaces", and the FLANN authors note that no exact algorithm for high-dimensional problems is known to beat linear search. The intuition: in 128 dimensions, points are nearly equidistant from each other, so the distance to a splitting plane is almost always smaller than the distance to the nearest neighbor, and no branch can be ruled out.

The workaround is to give up exactness. **Best-bin-first** (BBF), used by Lowe for SIFT, explores the tree's branches in order of promise, using a priority queue keyed by the distance from the query to the splitting plane that separates a branch from the path taken, and stops after examining a fixed number of candidate points (`checks`). The answer is the best found so far, which is usually, not always, the true nearest neighbor.

```python
def tree_search(root, X, q, checks):
    best, who = [np.inf, np.inf], [-1, -1]
    heap, tick, examined = [(0.0, 0, root)], 0, 0
    while heap and examined < checks:
        gap, _, node = heapq.heappop(heap)
        if gap >= best[1]:
            break
        while not node.leaf:
            diff = q[node.dim] - node.cut
            near, far = (node.left, node.right) if diff < 0 else (node.right, node.left)
            tick += 1
            heapq.heappush(heap, (diff * diff, tick, far))
            node = near
        dist = ((X[node.ids] - q) ** 2).sum(1)
        examined += len(node.ids)
        for d, i in zip(dist, node.ids):
            if d < best[0]:
                best[1], who[1], best[0], who[0] = best[0], who[0], d, i
            elif d < best[1]:
                best[1], who[1] = d, i
    return who, np.sqrt(best), examined
```

`heap` is Python's heap queue holding `(squared gap to the splitting plane, tie-breaker, subtree)`, so `heappop` always returns the most promising unexplored branch. The inner `while` walks down to a leaf, pushing the branch not taken onto the heap. The check `gap >= best[1]` is the exact-search stopping rule (nothing left can beat the second-best point), and `examined < checks` is the approximation. With `checks` set to a billion, this is exact search, which is how the table above was measured. With a budget, on the 89,117-descriptor database, a single tree gives:

```text
kd-tree,  200 checks: nearest found for 62% of queries, 120 of the 137 ratio-test matches kept, 0.3% of the database examined
kd-tree, 1000 checks: nearest found for 76% of queries, 130 of the 137 ratio-test matches kept, 1.2% of the database examined
kd-tree, 5000 checks: nearest found for 91% of queries, 136 of the 137 ratio-test matches kept, 5.6% of the database examined
```

Two readings. The true nearest neighbor is often missed (62% found at 200 checks), but the matches that *survive the ratio test* are largely preserved (120 of 137, then 130, then 136): those are the easy cases, where the nearest neighbor is far closer than the rest, which BBF finds early. Lowe makes the same remark, adding that the ratio test means "no need to exactly solve the most difficult cases in which many neighbors are at very similar distances", and he reports that stopping after 200 candidates with a 100,000-keypoint database gave about a hundredfold speedup with a loss of less than 5% of correct matches. This page's single tree at 200 checks loses 12% (120 of 137), more than his figure. I do not know which difference accounts for that: my simplified tree and priority bound, the data, or his implementation details.

**FLANN** (Fast Library for Approximate Nearest Neighbors), by Muja and Lowe, packages this family of ideas: several randomized k-d trees searched together, and a priority search over a hierarchical k-means tree, with automatic choice of algorithm and parameters for a target precision. OpenCV exposes it as `FlannBasedMatcher`. Setting up four randomized trees with a 50-check budget (algorithm 1 in OpenCV's parameter dictionary selects the k-d tree index) and comparing it with exact brute force on our 314 queries:

```text
OpenCV 4.10.0: brute force 667 ms; FLANN kd-trees 470 ms, nearest neighbor agrees with exact for 79%
```

FLANN is faster by a factor of 1.4 here, and its nearest neighbor agrees with the exact one for 79% of queries. That modest speedup is itself instructive: brute force with a matrix product is highly optimized, and approximate search starts paying off clearly only when the database is large relative to the number of queries. It is a tuning decision, not a free win. For binary descriptors, FLANN offers a different index, locality-sensitive hashing (LSH), selected as algorithm 6 in OpenCV's dictionary; on 481 ORB descriptors against a second view of the same scene its nearest neighbor agreed with the exact Hamming result for 93% of queries.

Back to the dock's question. Using the exact search with the ratio test on the 89,117 descriptors, 137 of the 314 query descriptors yield accepted matches, and each votes for the database image that owns its match:

```text
ratio-test matches: 137; votes for the true label 119, best other label 2
```

The true label collects 119 of the 137 votes and no other label more than 2, so the identification is not close, even though the photo was shrunk to 60%, rotated, and noised.

## 2.3.4.4 Choosing

| Situation | Reasonable choice | Why |
|---|---|---|
| A few thousand descriptors or fewer, floats | brute force with a matrix product | exact, simple, fast enough |
| Many descriptors, floats | FLANN randomized kd-trees, tuned `checks` | exactness is unaffordable; the ratio test tolerates misses |
| Binary descriptors | brute-force Hamming, or LSH when large | Hamming distance is cheap; LSH approximates it |
| Any | ratio test (0.8 as a start), optionally a cross-check | removes the matches a nearest neighbor cannot be trusted for |

## 2.3.4.5 The complete reference implementation

This script needs OpenCV (version 4.4 or later, for SIFT in the main module), NumPy and Pillow. It was run with Python 3.13.11, NumPy 2.3.5, Pillow 12.2.0 and OpenCV 4.10.0, took about 30 seconds, and ended with `all checks passed`. The two OpenCV timings vary from run to run and are not asserted.

```python
import heapq
import time
import cv2
import numpy as np
from PIL import Image

# ---------------- scene, transformed photo, features ----------------
def make_scene(seed=5, H=300, W=400):
    rng = np.random.default_rng(seed)
    img = 120 + 40 * np.arange(W)[None, :] / W * np.ones((H, 1))
    for _ in range(90):
        h, w = rng.integers(10, 60, 2)
        y, x = rng.integers(0, H - h), rng.integers(0, W - w)
        img[y:y + h, x:x + w] = rng.integers(30, 231)
    yy, xx = np.mgrid[0:H, 0:W]
    for _ in range(25):
        cy, cx, r = rng.integers(20, H - 20), rng.integers(20, W - 20), rng.integers(6, 25)
        img[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = rng.integers(30, 231)
    return np.clip(img, 0, 255)

def transform(img, scale, deg, fill, noise=2.0, seed=0):
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    h, w = img.shape
    small = im.resize((round(w * scale), round(h * scale)), Image.BOX) if scale < 1 else im
    rot = small.rotate(deg, resample=Image.BICUBIC, expand=True, fillcolor=int(fill))
    (sw, sh), (rw, rh), a = small.size, rot.size, np.radians(deg)
    def to_new(x, y):
        dx = x * scale + 0.5 * scale - 0.5 - (sw - 1) / 2
        dy = y * scale + 0.5 * scale - 0.5 - (sh - 1) / 2
        return dx * np.cos(a) + dy * np.sin(a) + (rw - 1) / 2, -dx * np.sin(a) + dy * np.cos(a) + (rh - 1) / 2
    return np.asarray(rot).astype(float) + np.random.default_rng(seed).normal(0, noise, (rh, rw)), to_new

SIFT = cv2.SIFT_create()

def features(img):
    """(x, y, scale) of each keypoint and its 128-number SIFT descriptor (OpenCV's implementation)."""
    kp, desc = SIFT.detectAndCompute(np.clip(img, 0, 255).astype(np.uint8), None)
    return np.array([(k.pt[0], k.pt[1], k.size / 2) for k in kp]), desc

# ---------------- brute-force nearest neighbors ----------------
def two_nearest(queries, database):
    """Indices and L2 distances of the two nearest database rows for each query row.
    Uses |a-b|^2 = |a|^2 + |b|^2 - 2 a.b, so all distances come from one matrix product."""
    sq = (queries ** 2).sum(1)[:, None] + (database ** 2).sum(1)[None, :] - 2 * queries @ database.T
    idx = np.argpartition(sq, 1, axis=1)[:, :2]
    rows = np.arange(len(queries))[:, None]
    idx = idx[rows, np.argsort(sq[rows, idx], axis=1)]
    return idx, np.sqrt(np.maximum(sq[rows, idx], 0))                # clip: rounding can give tiny negatives

# ---------------- a small kd-tree with best-bin-first search ----------------
class Node:
    pass

def build_tree(ids, X, leaf=16):
    node = Node()
    if len(ids) <= leaf:
        node.leaf, node.ids = True, ids
        return node
    pts = X[ids]
    dim = int(np.argmax(pts.var(axis=0)))                            # split along the most spread-out coordinate
    cut = np.median(pts[:, dim])
    left, right = ids[pts[:, dim] < cut], ids[pts[:, dim] >= cut]
    if len(left) == 0 or len(right) == 0:
        node.leaf, node.ids = True, ids
        return node
    node.leaf, node.dim, node.cut = False, dim, cut
    node.left, node.right = build_tree(left, X, leaf), build_tree(right, X, leaf)
    return node

def tree_search(root, X, q, checks):
    """Visit the most promising branches first; stop after `checks` points were examined, or when the
    next branch cannot hold anything closer than the second-best point found so far."""
    best, who = [np.inf, np.inf], [-1, -1]
    heap, tick, examined = [(0.0, 0, root)], 0, 0
    while heap and examined < checks:
        gap, _, node = heapq.heappop(heap)
        if gap >= best[1]:
            break
        while not node.leaf:
            diff = q[node.dim] - node.cut
            near, far = (node.left, node.right) if diff < 0 else (node.right, node.left)
            tick += 1
            heapq.heappush(heap, (diff * diff, tick, far))           # distance to the splitting plane
            node = near
        dist = ((X[node.ids] - q) ** 2).sum(1)
        examined += len(node.ids)
        for d, i in zip(dist, node.ids):
            if d < best[0]:
                best[1], who[1], best[0], who[0] = best[0], who[0], d, i
            elif d < best[1]:
                best[1], who[1] = d, i
    return who, np.sqrt(best), examined

if __name__ == "__main__":
    a, b = np.array([[1.0, 2.0]]), np.array([[4.0, 6.0]])
    print("distance by the identity: %.1f (direct: %.1f)" % (np.sqrt((a ** 2).sum() + (b ** 2).sum() - 2 * (a * b).sum()), np.linalg.norm(a - b)))

    A = make_scene()
    B, to_new = transform(A, 0.6, 25, A.mean())
    kA, dA = features(A)
    kB, dB = features(B)
    idx, dist = two_nearest(dA, dB)
    ratio = dist[:, 0] / dist[:, 1]

    # ground truth from the known transformation
    px = np.array([to_new(x, y) for x, y, _ in kA])
    inside = (px[:, 0] >= 0) & (px[:, 0] < B.shape[1]) & (px[:, 1] >= 0) & (px[:, 1] < B.shape[0])
    has_true = np.zeros(len(kA), bool)
    right = np.zeros(len(kA), bool)
    for i in np.nonzero(inside)[0]:
        es = kA[i, 2] * 0.6
        near = np.hypot(kB[:, 0] - px[i, 0], kB[:, 1] - px[i, 1]) <= max(es, 2)
        has_true[i] = (near & (kB[:, 2] / es > 2 ** -0.5) & (kB[:, 2] / es < 2 ** 0.5)).any()
        j = idx[i, 0]
        right[i] = np.hypot(kB[j, 0] - px[i, 0], kB[j, 1] - px[i, 1]) <= max(kB[j, 2], 2)
    print("A has %d keypoints, B has %d; %d of A's keypoints have a true counterpart in B" % (len(kA), len(kB), has_true.sum()))
    print("nearest neighbor is the right one for %d of %d (the rest are false matches)" % (right.sum(), inside.sum()))
    print("median distance ratio: right matches %.2f, false matches %.2f" % (np.median(ratio[inside & right]), np.median(ratio[inside & ~right])))
    bins = np.arange(0, 1.01, 0.1)
    print("ratio bin    :", " ".join("%4.1f" % x for x in bins[:-1]))
    print("right matches:", " ".join("%4d" % x for x in np.histogram(ratio[inside & right], bins)[0]))
    print("false matches:", " ".join("%4d" % x for x in np.histogram(ratio[inside & ~right], bins)[0]))

    n_false, n_right = (inside & ~right).sum(), right.sum()
    table = {}
    for tau in (0.6, 0.7, 0.8, 0.9, 1.0):
        kept = inside & (ratio < tau)
        table[tau] = (int((kept & right).sum()), int((kept & ~right).sum()))
        print("ratio < %.1f: kept %3d (%3d right, %2d false): %3.0f%% of the false matches removed, %2.0f%% of the right ones lost" %
              (tau, kept.sum(), *table[tau], 100 * (1 - table[tau][1] / n_false), 100 * (1 - table[tau][0] / n_right)))
    for thr in (150, 250, 350):
        kept = inside & (dist[:, 0] < thr)
        print("distance < %d: kept %3d (%3d right, %2d false)" % (thr, kept.sum(), (kept & right).sum(), (kept & ~right).sum()))
    back, _ = two_nearest(dB, dA)
    mutual = inside & (back[idx[:, 0], 0] == np.arange(len(kA)))
    print("cross-check only: kept %d (%d right, %d false)" % (mutual.sum(), (mutual & right).sum(), (mutual & ~right).sum()))
    both = mutual & (ratio < 0.8)
    print("ratio < 0.8 and cross-check: kept %d (%d right, %d false)" % (both.sum(), (both & right).sum(), (both & ~right).sum()))

    # ---- a bigger database: this label plus 399 other synthetic scenes ----
    parts = [dA] + [features(make_scene(seed=100 + s))[1] for s in range(1, 400)]
    owner = np.concatenate([np.full(len(p), i) for i, p in enumerate(parts)])
    db = np.vstack(parts).astype(np.float32)
    print("database: %d descriptors from %d images" % (len(db), len(parts)))
    eidx, edist = two_nearest(dB, db)
    kept_exact = edist[:, 0] / edist[:, 1] < 0.8
    votes = np.bincount(owner[eidx[kept_exact, 0]], minlength=len(parts))
    print("ratio-test matches: %d; votes for the true label %d, best other label %d" %
          (kept_exact.sum(), votes[0], np.sort(votes[1:])[-1]))

    root = build_tree(np.arange(len(db)), db.astype(float))
    for checks in (200, 1000, 5000):
        found = kept = 0
        examined = []
        for q, ei, ed in zip(dB, eidx, edist):
            who, d, e = tree_search(root, db, q, checks)
            examined.append(e)
            found += who[0] == ei[0]
            kept += bool(ed[0] / ed[1] < 0.8) and who[0] == ei[0] and d[0] / d[1] < 0.8
        print("kd-tree, %4d checks: nearest found for %2.0f%% of queries, %d of the %d ratio-test matches kept, %.1f%% of the database examined" %
              (checks, 100 * found / len(dB), kept, kept_exact.sum(), 100 * np.mean(examined) / len(db)))

    sample = [tree_search(root, db, q, 10 ** 9)[2] for q in dB[:30]]
    print("exact kd-tree search on SIFT descriptors examines %.0f%% of the database" % (100 * np.mean(sample) / len(db)))
    for D in (2, 8, 32, 128):
        X = np.random.default_rng(0).normal(size=(20000, D))
        r = build_tree(np.arange(20000), X)
        ex = [tree_search(r, X, q, 10 ** 9)[2] for q in np.random.default_rng(1).normal(size=(30, D))]
        print("random points in %3d dimensions: exact search examines %5.1f%% of them" % (D, 100 * np.mean(ex) / 20000))

    def timed(fn, reps=3):
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter(); out = fn(); ts.append(time.perf_counter() - t0)
        return 1000 * float(np.median(ts)), out
    t_bf, r_bf = timed(lambda: cv2.BFMatcher(cv2.NORM_L2).knnMatch(dB, db, k=2))
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=50))      # algorithm 1 = randomized kd-trees
    t_fl, r_fl = timed(lambda: flann.knnMatch(dB, db, k=2))
    agree = np.mean([m[0].trainIdx == e for m, e in zip(r_fl, eidx[:, 0])])
    print("OpenCV %s: brute force %.0f ms; FLANN kd-trees %.0f ms, nearest neighbor agrees with exact for %.0f%%" %
          (cv2.__version__, t_bf, t_fl, 100 * agree))
    orb = cv2.ORB_create(500)
    B1, _ = transform(A, 1.0, 0, A.mean())                              # same view, new noise
    kpa, da = orb.detectAndCompute(np.clip(A, 0, 255).astype(np.uint8), None)
    kpb, dbb = orb.detectAndCompute(np.clip(B1, 0, 255).astype(np.uint8), None)
    lsh = cv2.FlannBasedMatcher(dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1), dict(checks=50))
    exact_h = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, dbb, k=2)
    approx_h = lsh.knnMatch(da, dbb, k=2)
    print("FLANN LSH on %d ORB descriptors (Hamming): nearest neighbor agrees with exact for %.0f%%" %
          (len(da), 100 * np.mean([x[0].trainIdx == y[0].trainIdx for x, y in zip(approx_h, exact_h)])))

    # --- checks
    assert abs(np.sqrt((a ** 2).sum() + (b ** 2).sum() - 2 * (a * b).sum()) - 5.0) < 1e-12
    assert table[0.8][1] < 0.2 * n_false and table[0.8][0] > 0.9 * n_right and table[1.0][1] == n_false
    assert np.median(ratio[inside & right]) < 0.4 < 0.8 < np.median(ratio[inside & ~right])
    assert votes[0] > 10 * np.sort(votes[1:])[-1]
    assert 100 * np.mean(sample) / len(db) > 80 and agree > 0.6
    print("all checks passed")
```

## 2.3.4.6 Try it yourself

1. Use the identity to compute the squared distance between `a = (1, 2, 2)` and `b = (4, 6, 2)`, and check it directly.
2. A query's nearest neighbor is at distance 80 and the second-nearest at 90; another query has 60 and 160. What are the ratios, and what does each suggest at a cutoff of 0.8?
3. From the ratio-test table, pick a cutoff for a pipeline whose next step can cope with about one false match in ten, and say what you lose.
4. Why does a kd-tree help for points in 2 dimensions but not in 128, even though the tree is built the same way?

**Solutions.**

1. `|a|^2 = 9`, `|b|^2 = 56` and `a.b = 4 + 12 + 4 = 20`, so the identity gives 9 + 56 - 40 = 25. Directly, (1-4)^2 + (2-6)^2 + (2-2)^2 = 9 + 16 + 0 = 25.
2. 80 / 90 = 0.89, rejected at 0.8: two descriptors almost equally near, so the nearest is probably not special. 60 / 160 = 0.375, accepted: the nearest is far more similar than anything else, which is how a true counterpart looks.
3. One false in ten is about 10%. At 0.8 the table gives 11 false of 152 kept (7%), which fits; at 0.9 it is 28 of 170 (16%), too many. So 0.8, losing 3% of the right matches. If the next step needs fewer false matches, 0.7 gives 2 false of 135 at the cost of 8% of the right matches.
4. The tree prunes a branch when the splitting plane is farther from the query than the best distance found so far. In 2 dimensions that happens often. In 128 dimensions, distances between points concentrate (nearly everything is about equally far), so the plane is almost always closer than the nearest neighbor and nothing can be pruned. The measured numbers show this: 0.1% examined in 2 dimensions, 100% at 32 and 128.

Matching is two decisions: whether a pair is real, which the ratio test answers by asking how much better the best candidate is than the next, and how much exactness to pay for, which approximate search answers by betting that the pairs worth keeping are the ones that are easy to find.

## Sources

- D. G. Lowe, ["Distinctive Image Features from Scale-Invariant Keypoints"](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf), International Journal of Computer Vision, 60(2), 2004, Section 7. Supports the nearest-to-second-nearest ratio test (rejecting ratios above 0.8 removes 90% of false matches and less than 5% of correct ones, in his data), the statement that k-d trees give no speedup over exhaustive search beyond about 10 dimensions, the Best-Bin-First algorithm and the cutoff of 200 candidates with about a hundredfold speedup and under 5% loss of correct matches for 100,000 keypoints. Read from the author's PDF.
- M. Muja and D. G. Lowe, ["Fast Approximate Nearest Neighbors with Automatic Algorithm Configuration"](https://www.cs.ubc.ca/~lowe/papers/09muja.pdf), VISAPP 2009. Supports the description of FLANN: randomized k-d trees, a priority search over hierarchical k-means trees, automatic parameter selection, and the absence of known exact high-dimensional algorithms faster than linear search. Only the first two pages of this document were available to me, so details beyond the abstract and introduction are not cited.
- OpenCV, `cv2.BFMatcher`, `cv2.FlannBasedMatcher` and `cv2.SIFT_create`, run locally (OpenCV 4.10.0); the online documentation returned HTTP 403 to this tool, so the index-algorithm numbers used here (1 for k-d trees, 6 for LSH) are taken from the working calls in the script, not from documentation.
- NumPy, [numpy.argpartition](https://numpy.org/doc/stable/reference/generated/numpy.argpartition.html). Supports selecting the smallest elements of each row without a full sort.

The synthetic scene, the 400-scene database, the transformation and all counts are illustrative, from one run with fixed seeds. Retrieval results on real labels will differ. The timings are single-machine medians.

Verified on: 2026-12-11
