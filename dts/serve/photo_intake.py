"""Photo intake for serving: turn a listing's raw photos into the contract's photo fields.

Used by ``POST /v1/photo-audit`` and by ``POST /v1/score`` when a record carries
``photos`` (base64-encoded images). The audit runs the bundle's pinned photo
scorer (``dts.explain.photos``) so serving and the training history use the
same measurement; ``python -m dts.serve.batch photo-backfill`` computes the
same fields for historical listings.

What the audit fills:

* ``photo_count``          number of decodable photos
* ``photo_quality_score``  mean quality of the best ``top_k`` photos (0-1)
* ``brightness``           mean luminance of the photo set (0-1)
* ``photo_duplicate_share`` share of photos that near-duplicate another photo
  in the same listing (dHash, Hamming <= 6): a sign of reused or stock images

``angle_coverage`` and ``background_clutter`` need a view/scene model
(``ClipViewClassifier`` adapter); until one is enabled they must still come
from the request.

Safety: strict base64; at most ``MAX_PHOTOS`` photos and ``MAX_PHOTO_BYTES``
per photo; images over ``MAX_PIXELS`` are refused before decoding (Pillow
decompression-bomb guard). Errors name the problem, never the content.
"""

from __future__ import annotations

import base64
import binascii
import io

import numpy as np

from dts.explain.photos import HeuristicQualityScorer, QualityScorer, dhash, near_duplicates

MAX_PHOTOS = 60
MAX_PHOTO_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 40_000_000
TOP_K = 8


class PhotoError(ValueError):
    """A photo could not be accepted; the message never contains photo content."""


def decode_photo(b64: object) -> bytes:
    from PIL import Image

    if not isinstance(b64, str) or not b64:
        raise PhotoError("photo must be a non-empty base64 string")
    if len(b64) > MAX_PHOTO_BYTES * 4 // 3 + 8:
        raise PhotoError(f"photo larger than {MAX_PHOTO_BYTES // (1024 * 1024)} MB")
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError):
        raise PhotoError("photo is not valid base64") from None
    try:
        with Image.open(io.BytesIO(raw)) as img:
            w, h = img.size
            if w * h > MAX_PIXELS:
                raise PhotoError("photo has too many pixels")
            img.verify()
    except PhotoError:
        raise
    except Exception:  # noqa: BLE001 - any decoder failure is a bad image
        raise PhotoError("photo is not a readable image") from None
    return raw


def audit_photos(photos: list[bytes], scorer: QualityScorer | None = None, top_k: int = TOP_K) -> dict:
    """Contract photo fields for one listing from its decoded photos."""
    from PIL import Image

    scorer = scorer or HeuristicQualityScorer()
    if not photos:
        return {"photo_count": 0, "photo_quality_score": 0.0, "brightness": None, "photo_duplicate_share": 0.0,
                "photo_scorer": f"{scorer.name}:{scorer.version}"}
    scores = [scorer.score(p) for p in photos]
    q = sorted((s["quality"] for s in scores), reverse=True)
    lum = []
    for p in photos:
        with Image.open(io.BytesIO(p)) as img:
            g = img.convert("L")
            g.thumbnail((256, 256))
            lum.append(float(np.asarray(g, dtype=float).mean() / 255.0))
    hashes = {str(i): dhash(p) for i, p in enumerate(photos)}
    dup = {b for _, b, _ in near_duplicates(hashes)}
    return {"photo_count": len(photos), "photo_quality_score": round(float(np.mean(q[:top_k])), 4),
            "brightness": round(float(np.mean(lum)), 4),
            "photo_duplicate_share": round(len(dup) / len(photos), 4),
            "photo_scorer": f"{scorer.name}:{scorer.version}"}


def audit_listing_b64(photos_b64: object, scorer: QualityScorer | None = None) -> dict:
    if not isinstance(photos_b64, list):
        raise PhotoError("photos must be a list of base64 strings")
    if len(photos_b64) > MAX_PHOTOS:
        raise PhotoError(f"at most {MAX_PHOTOS} photos per listing")
    return audit_photos([decode_photo(p) for p in photos_b64], scorer)


def apply_to_records(records: list, scorer: QualityScorer | None = None) -> tuple[list, dict[int, dict], dict[int, str]]:
    """Fill photo fields of score records that carry ``photos``.

    Returns (records without the raw photos, audit per record index, photo error per record index).
    A record whose photos fail is passed on without them and reported, so the
    service rejects it with the photo error instead of scoring stale fields.
    """
    out, audits, errors = [], {}, {}
    for i, r in enumerate(records):
        if not isinstance(r, dict) or "photos" not in r:
            out.append(r)
            continue
        r = dict(r)
        photos = r.pop("photos")
        try:
            a = audit_listing_b64(photos, scorer)
        except PhotoError as exc:
            errors[i] = str(exc)
            out.append(r)
            continue
        audits[i] = a
        r["photo_count"] = a["photo_count"]
        r["photo_quality_score"] = a["photo_quality_score"]
        if a["brightness"] is not None:
            r["brightness"] = a["brightness"]
        out.append(r)
    return out, audits, errors
