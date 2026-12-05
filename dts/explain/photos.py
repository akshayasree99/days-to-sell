"""Listing-photo audit: a pluggable quality scorer, near-duplicate detection and view coverage.

What ships by default (no model weights, no new dependency):

* ``HeuristicQualityScorer``: seven no-reference measures (sharpness, exposure,
  clipping, contrast, Immerkaer noise, Hasler-Suesstrunk colourfulness,
  resolution), each mapped to 0-1 and combined with fixed weights. A
  technical-quality screen, validated by ``degradation_benchmark`` (each
  degradation must lower the score monotonically).
* ``LearnedQualityScorer``: the same features plus the heuristic score in a
  gradient-boosted model trained on dealer-labelled photos; it reports
  cross-validated Spearman and is ``ready`` only above a threshold and above
  the heuristic. This is the licence-clean path to a
  learned score (no pretrained weights).
* ``dhash`` / ``near_duplicates``: 64-bit difference hashes and Hamming-distance
  matching to flag stock or reused photos across listings (the approach of
  idealo/imagededup, Apache-2.0, reimplemented in a few lines).

Adapters behind the same interface, enabled only after a licence review and a
labelled validation set from dealer photos:

* ``ClipViewClassifier``: zero-shot view labelling (front, rear, sides,
  interior, dashboard, engine bay, wheels, cargo) with OpenCLIP (MIT code;
  check the licence of the chosen pretrained weights). It turns a photo set
  into ``angle_coverage`` without hand labelling.
* A deep no-reference quality model (NIMA- or MUSIQ-style) can replace the
  learned scorer's features later. Note: IQA-PyTorch/pyiqa is CC BY-NC-SA 4.0
  (non-commercial), so it cannot ship in a commercial product.

Scores must be validated against dealer-labelled photos before they replace
the listing's ``photo_quality_score``.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Protocol

import numpy as np

VIEWS = ("front", "rear", "driver side", "passenger side", "front three-quarter", "rear three-quarter",
         "interior", "dashboard")


class QualityScorer(Protocol):
    name: str
    version: str

    def score(self, image_bytes: bytes) -> dict[str, float]: ...


def _gray(image_bytes: bytes, max_side: int = 512) -> np.ndarray:
    from PIL import Image

    img = Image.open(io.BytesIO(image_bytes)).convert("L")
    img.thumbnail((max_side, max_side))
    return np.asarray(img, dtype=float) / 255.0


def _rgb(image_bytes: bytes, max_side: int = 512) -> np.ndarray:
    from PIL import Image

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img.thumbnail((max_side, max_side))
    return np.asarray(img, dtype=float) / 255.0


def quality_features(image_bytes: bytes) -> dict[str, float]:
    """No-reference technical-quality measures, each scaled to 0-1 (1 = better).

    * sharpness     log variance of the Laplacian (focus / motion blur)
    * exposure      closeness of mean luminance to mid-grey
    * clipping      1 - share of blown highlights and crushed shadows
    * contrast      luminance standard deviation
    * noise         1 - Immerkaer (1996) fast noise sigma estimate, scaled
    * colorfulness  Hasler & Suesstrunk (2003) colourfulness, scaled
    * resolution    shorter side relative to 768 px
    """
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as im:
        w, h = im.size
    rgb = _rgb(image_bytes)
    g = rgb @ np.array([0.299, 0.587, 0.114])
    # Tonal measures on a 3x3-smoothed image so sensor noise does not inflate contrast.
    sm = sum(g[i:g.shape[0] - 2 + i, j:g.shape[1] - 2 + j] for i in range(3) for j in range(3)) / 9.0
    mean = float(sm.mean())
    exposure = float(np.clip(1 - abs(mean - 0.5) / 0.5, 0, 1))
    clipped = float(((sm > 0.98) | (sm < 0.02)).mean())
    clipping = float(np.clip(1 - clipped / 0.25, 0, 1))
    contrast = float(np.clip(sm.std() / 0.25, 0, 1))
    # Immerkaer: convolve with the difference of two Laplacians; sigma = sqrt(pi/2) / (6 (W-2)(H-2)) * sum|.|
    k = (g[:-2, :-2] - 2 * g[:-2, 1:-1] + g[:-2, 2:] - 2 * g[1:-1, :-2] + 4 * g[1:-1, 1:-1] - 2 * g[1:-1, 2:]
         + g[2:, :-2] - 2 * g[2:, 1:-1] + g[2:, 2:])
    sigma = float(np.sqrt(np.pi / 2) * np.abs(k).sum() / (6 * k.size))
    noise = float(np.clip(1 - sigma / 0.15, 0, 1))
    # Sharpness = Laplacian variance net of what white noise alone contributes
    # (20 sigma^2 for the 5-point Laplacian), so grain is not mistaken for detail.
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    detail = max(float(lap.var()) - 20.0 * sigma ** 2, 0.0)
    sharp = float(np.clip(np.log1p(detail * 1e4) / np.log1p(50.0), 0, 1))
    rg = rgb[..., 0] - rgb[..., 1]
    yb = 0.5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2]
    colorful = float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))
    colorfulness = float(np.clip(colorful / 0.35, 0, 1))
    resolution = float(np.clip(min(w, h) / 768, 0, 1))
    return {"sharpness": sharp, "exposure": exposure, "clipping": clipping, "contrast": contrast,
            "noise": noise, "colorfulness": colorfulness, "resolution": resolution}


FEATURE_NAMES = ("sharpness", "exposure", "clipping", "contrast", "noise", "colorfulness", "resolution")
HEURISTIC_WEIGHTS = {"sharpness": 0.30, "exposure": 0.15, "clipping": 0.10, "contrast": 0.10, "noise": 0.15,
                     "colorfulness": 0.05, "resolution": 0.15}


@dataclass
class HeuristicQualityScorer:
    """Fixed-weight combination of ``quality_features``: a technical screen, not an aesthetic model."""

    name: str = "heuristic"
    version: str = "2.1"

    def score(self, image_bytes: bytes) -> dict[str, float]:
        f = quality_features(image_bytes)
        quality = sum(HEURISTIC_WEIGHTS[k] * f[k] for k in FEATURE_NAMES)
        return {"quality": round(quality, 4), **{k: round(v, 4) for k, v in f.items()}}


class LearnedQualityScorer:
    """Quality model trained on dealer-labelled photos (e.g. 1-5 ratings rescaled to 0-1).

    Gradient-boosted trees on ``quality_features`` plus the heuristic score, so
    the model starts from the heuristic and learns corrections. Only features
    that are monotone by construction (sharpness, noise, resolution and the
    heuristic itself) carry monotone constraints; tonal measures can matter in
    either direction (e.g. blur raises clipping). Leaf size scales with the data.
    ``fit`` reports the cross-validated Spearman rank correlation with the
    labels next to the heuristic's; ``ready`` is True only if the model reaches
    ``min_spearman`` *and* beats the heuristic, and only then should it replace
    the heuristic (``audit_listing(scorer=...)``). No pretrained weights.
    """

    name = "learned"
    MONOTONE = {"sharpness": 1, "noise": 1, "resolution": 1}

    def __init__(self, min_spearman: float = 0.6, seed: int = 0):
        self.min_spearman = min_spearman
        self.seed = seed
        self.model = None
        self.report: dict = {}
        self.version = "unfitted"

    @staticmethod
    def _row(f: dict) -> list[float]:
        return [f[k] for k in FEATURE_NAMES] + [sum(HEURISTIC_WEIGHTS[k] * f[k] for k in FEATURE_NAMES)]

    def _model(self, n: int):
        from sklearn.ensemble import HistGradientBoostingRegressor

        cst = [self.MONOTONE.get(k, 0) for k in FEATURE_NAMES] + [1]
        return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=7,
                                             min_samples_leaf=max(5, n // 20), l2_regularization=1.0,
                                             monotonic_cst=cst, random_state=self.seed)

    def fit(self, photos: list[bytes], labels: np.ndarray, folds: int = 5) -> "LearnedQualityScorer":
        from scipy.stats import spearmanr

        labels = np.asarray(labels, float)
        if len(photos) != len(labels) or len(photos) < 50:
            raise ValueError("need at least 50 labelled photos (one label per photo)")
        x = np.array([self._row(quality_features(p)) for p in photos])
        fold = np.random.default_rng(self.seed).integers(0, folds, len(labels))
        oof = np.empty(len(labels))
        for k in range(folds):
            tr, te = fold != k, fold == k
            oof[te] = self._model(int(tr.sum())).fit(x[tr], labels[tr]).predict(x[te])
        rho = float(spearmanr(oof, labels).statistic)
        self.model = self._model(len(labels)).fit(x, labels)
        self.report = {"n_labelled": int(len(labels)), "cv_spearman": round(rho, 4), "min_spearman": self.min_spearman,
                       "heuristic_spearman": round(float(spearmanr(x[:, -1], labels).statistic), 4)}
        self.version = f"cv{rho:.2f}"
        return self

    @property
    def ready(self) -> bool:
        r = self.report
        return (self.model is not None and r.get("cv_spearman", -1) >= self.min_spearman
                and r["cv_spearman"] > r.get("heuristic_spearman", -1))

    def score(self, image_bytes: bytes) -> dict[str, float]:
        if self.model is None:
            raise RuntimeError("LearnedQualityScorer is not fitted")
        f = quality_features(image_bytes)
        q = float(np.clip(self.model.predict(np.array([self._row(f)]))[0], 0, 1))
        return {"quality": round(q, 4), **{k: round(v, 4) for k, v in f.items()}}


def degrade(image_bytes: bytes, kind: str, level: float, seed: int = 0) -> bytes:
    """Controlled degradations for validating scorers (blur, dark, bright, noise, lowres)."""
    from PIL import Image, ImageEnhance, ImageFilter

    im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    if kind == "blur":
        im = im.filter(ImageFilter.GaussianBlur(radius=6 * level))
    elif kind == "dark":
        im = ImageEnhance.Brightness(im).enhance(1 - 0.85 * level)
    elif kind == "bright":
        im = ImageEnhance.Brightness(im).enhance(1 + 2.0 * level)
    elif kind == "noise":
        a = np.asarray(im, float) + np.random.default_rng(seed).normal(0, 60 * level, (im.height, im.width, 3))
        im = Image.fromarray(np.clip(a, 0, 255).astype("uint8"))
    elif kind == "lowres":
        w, h = im.size
        f = max(1 - 0.85 * level, 0.1)
        im = im.resize((max(int(w * f), 8), max(int(h * f), 8)), Image.Resampling.BILINEAR)
    else:
        raise ValueError(kind)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def synthetic_scene(seed: int = 0, size: int = 512) -> bytes:
    """A structured, in-focus test image (shapes and gradients), not random noise."""
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / size
    base = np.stack([0.35 + 0.3 * xx, 0.4 + 0.2 * yy, 0.5 - 0.2 * xx], -1) * 255
    im = Image.fromarray(base.astype("uint8"))
    d = ImageDraw.Draw(im)
    for _ in range(25):
        x0, y0 = rng.integers(0, size - 40, 2)
        x1, y1 = x0 + rng.integers(20, 160), y0 + rng.integers(20, 160)
        col = tuple(int(c) for c in rng.integers(20, 235, 3))
        (d.rectangle if rng.random() < 0.5 else d.ellipse)([int(x0), int(y0), int(x1), int(y1)], fill=col,
                                                            outline=(0, 0, 0), width=2)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def degradation_benchmark(n_scenes: int = 6, levels=(0.0, 0.33, 0.66, 1.0), scorer: QualityScorer | None = None) -> dict:
    """Share of (scene, degradation) pairs where the quality score falls as severity rises."""
    scorer = scorer or HeuristicQualityScorer()
    out = {}
    for kind in ("blur", "dark", "bright", "noise", "lowres"):
        ok = 0
        for sd in range(n_scenes):
            scene = synthetic_scene(sd)
            q = [scorer.score(degrade(scene, kind, lv, sd) if lv else scene)["quality"] for lv in levels]
            ok += int(all(a > b for a, b in zip(q, q[1:])))
        out[kind] = round(ok / n_scenes, 3)
    return out


def dhash(image_bytes: bytes, size: int = 8) -> int:
    from PIL import Image

    img = Image.open(io.BytesIO(image_bytes)).convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    px = np.asarray(img, dtype=float)
    bits = (px[:, 1:] > px[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def hamming(a: int, b: int) -> int:
    return int(bin(a ^ b).count("1"))


def near_duplicates(hashes: dict[str, int], max_distance: int = 6) -> list[tuple[str, str, int]]:
    keys = list(hashes)
    out = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            d = hamming(hashes[a], hashes[b])
            if d <= max_distance:
                out.append((a, b, d))
    return out


def audit_listing(photos: list[bytes], scorer: QualityScorer | None = None, top_k: int = 8) -> dict:
    """Listing-level photo features in the data contract's units."""
    scorer = scorer or HeuristicQualityScorer()
    if not photos:
        return {"photo_count": 0, "photo_quality_score": 0.0, "duplicate_share": 0.0, "scorer": scorer.name}
    q = sorted((scorer.score(p)["quality"] for p in photos), reverse=True)
    hashes = {str(i): dhash(p) for i, p in enumerate(photos)}
    dup = {x for pair in near_duplicates(hashes) for x in pair[1:2]}
    return {"photo_count": len(photos), "photo_quality_score": round(float(np.mean(q[:top_k])), 4),
            "duplicate_share": round(len(dup) / len(photos), 4), "scorer": f"{scorer.name}:{scorer.version}"}


class ClipViewClassifier:
    """Zero-shot view labels with OpenCLIP. Optional: needs ``open_clip_torch`` and weights."""

    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k"):
        try:
            import open_clip  # noqa: F401
            import torch  # noqa: F401
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("ClipViewClassifier needs `open_clip_torch` and `torch`; it is an optional adapter.") from exc
        import open_clip
        import torch

        self.torch = torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        tok = open_clip.get_tokenizer(model_name)
        with torch.no_grad():
            t = self.model.encode_text(tok([f"a photo of the {v} of a used car" for v in VIEWS]))
        self.text = t / t.norm(dim=-1, keepdim=True)

    def views(self, photos: list[bytes], min_prob: float = 0.35) -> set[str]:  # pragma: no cover
        from PIL import Image

        found = set()
        for p in photos:
            img = self.preprocess(Image.open(io.BytesIO(p)).convert("RGB")).unsqueeze(0)
            with self.torch.no_grad():
                f = self.model.encode_image(img)
            probs = (100 * (f / f.norm(dim=-1, keepdim=True)) @ self.text.T).softmax(-1)[0]
            k = int(probs.argmax())
            if float(probs[k]) >= min_prob:
                found.add(VIEWS[k])
        return found
