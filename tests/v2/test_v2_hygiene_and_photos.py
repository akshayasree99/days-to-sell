"""Import hygiene (truth and GPL code stay out of the product) and the photo audit utilities."""

from __future__ import annotations

import ast
import io
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "dts"
PRODUCT = ["features.py", "data.py", "config.py", "detect", "explain", "fix/actions.py", "fix/effects.py",
           "fix/policy.py", "serve"]


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
    return out


def _files():
    for p in PRODUCT:
        q = ROOT / p
        yield from ([q] if q.is_file() else sorted(q.rglob("*.py")))


def test_product_code_never_imports_ground_truth():
    for f in _files():
        assert not any(m.startswith("dts.sim") for m in _imports(f)), f


def test_gpl_survival_library_is_benchmark_only():
    for f in _files():
        if f.name == "models.py":
            continue      # StaticRSF imports sksurv lazily and is excluded from SHIPPABLE
        assert not any(m.startswith("sksurv") for m in _imports(f)), f
    from dts.detect.models import SHIPPABLE

    assert all("rsf" not in m for m in SHIPPABLE)


def _img(sharp: bool, seed: int = 0) -> bytes:
    from PIL import Image, ImageFilter

    rng = np.random.default_rng(seed)
    a = (rng.random((256, 256)) * 255).astype("uint8")
    im = Image.fromarray(a).convert("RGB")
    if not sharp:
        im = im.filter(ImageFilter.GaussianBlur(6))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def test_heuristic_scores_sharp_above_blurred_and_noise_is_not_detail():
    from dts.explain.photos import HeuristicQualityScorer, degrade, synthetic_scene

    s = HeuristicQualityScorer()
    scene = synthetic_scene(0)
    assert s.score(scene)["sharpness"] > s.score(degrade(scene, "blur", 0.7))["sharpness"]
    assert s.score(_img(True))["sharpness"] < 0.2      # pure random noise is grain, not detail


def test_near_duplicates_are_found():
    from dts.explain.photos import audit_listing, dhash, hamming

    a, b = _img(True, 1), _img(True, 2)
    assert hamming(dhash(a), dhash(a)) == 0 and hamming(dhash(a), dhash(b)) > 6
    audit = audit_listing([a, a, b])
    assert audit["photo_count"] == 3 and audit["duplicate_share"] > 0


def test_every_degradation_lowers_the_quality_score():
    from dts.explain.photos import degradation_benchmark

    assert all(v == 1.0 for v in degradation_benchmark(n_scenes=3).values())


def test_learned_scorer_reports_cross_validated_agreement():
    from dts.explain.photos import LearnedQualityScorer, degrade, synthetic_scene

    rng = np.random.default_rng(0)
    photos, labels = [], []
    for i in range(80):
        kind = ("blur", "dark", "noise", "lowres")[i % 4]
        lv = float(rng.uniform(0, 1))
        photos.append(degrade(synthetic_scene(i % 10), kind, lv, i) if lv > 0.02 else synthetic_scene(i % 10))
        labels.append(1 - lv)                                   # a "rater" who penalises severity
    s = LearnedQualityScorer(min_spearman=0.6).fit(photos, labels)
    assert s.ready and s.report["cv_spearman"] >= 0.8
    assert s.report["cv_spearman"] > s.report["heuristic_spearman"]       # learns beyond the fixed weights
    assert 0 <= s.score(photos[0])["quality"] <= 1


def test_scenarios_restore_world_constants():
    from dts.sim import world as W
    from dts.sim.scenarios import SCENARIOS, patched_world

    before = W.WEIBULL_SHAPE, W.POLICY_HIDDEN_FRAILTY
    with patched_world(SCENARIOS["exponential_baseline"]["world"]):
        assert W.WEIBULL_SHAPE == 1.0
    with patched_world(SCENARIOS["hidden_confounding"]["world"]):
        assert W.POLICY_HIDDEN_FRAILTY > 0
    assert (W.WEIBULL_SHAPE, W.POLICY_HIDDEN_FRAILTY) == before


def test_v2_console_runs_without_exceptions(tmp_path, monkeypatch):
    import json

    import pandas as pd
    from streamlit.testing.v1 import AppTest

    console = Path(__file__).resolve().parents[2] / "app_v2" / "console.py"
    d = pd.DataFrame({"vehicle_id": ["V1", "V2"], "dealer_id": ["D1", "D2"], "risk_tier": ["HIGH", "NORMAL"],
                      "p_no_sale_30d": [0.8, 0.2], "p_retail_before_aged_limit": [0.3, 0.9],
                      "days_to_aged_limit": [20, 50], "days_remaining_p10": [5.0, 2.0], "days_remaining_p90": [None, 40.0],
                      "stall_flag": [True, False], "decision": ["QUEUE_FIX", "MONITOR"], "tasks": ["RESHOOT_PHOTOS", ""],
                      "expected_value_usd": [80.0, 0.0], "RESHOOT_PHOTOS_applicable": [True, False],
                      "RESHOOT_PHOTOS_whatif_uplift": [0.12, None], "RESHOOT_PHOTOS_effect_point": [0.10, None],
                      "RESHOOT_PHOTOS_effect_lcb": [0.06, None], "RESHOOT_PHOTOS_qualifies": [True, False],
                      "input_review_flags": ["", ""],
                      "explanation": [json.dumps({"n_peers": 5, "tier": "T1_make_model_trim", "reliability": "HIGH",
                                                  "narrative": "text", "group_days": {"photo": 6.0, "price": 1.0}}), None]})
    path = tmp_path / "decisions.parquet"
    d.to_parquet(path)
    monkeypatch.setenv("DTS_CONSOLE_DECISIONS", str(path))
    monkeypatch.setenv("DTS_CONSOLE_MODELS", str(tmp_path))
    for page in ("Action queue", "Unit detail", "Model health"):
        at = AppTest.from_file(str(console), default_timeout=30).run()
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, page
