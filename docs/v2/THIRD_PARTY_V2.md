# Third-party software in the Days-to-Sell v2 service

Runtime (shipped in the container; direct dependencies in `deploy/requirements-serving.in`,
the full pinned set in `deploy/requirements-serving.lock`, which the image installs):

| Package | Version | Licence |
|---|---|---|
| numpy | 2.4.6 | BSD-3-Clause |
| pandas | 3.1.2 | BSD-3-Clause |
| pyarrow | 26.0.1 | Apache-2.0 |
| scipy | 1.17.1 | BSD-3-Clause |
| scikit-learn | 1.9.1 | BSD-3-Clause |
| lightgbm | 4.7.0 | MIT |
| joblib | 1.6.0 | BSD-3-Clause |
| PyYAML | 6.0.4 | MIT |
| Pillow | 13.0.0 | MIT-CMU (HPND) |
| starlette | 1.10.0 | BSD-3-Clause |
| uvicorn | 0.55.0 | BSD-3-Clause |

Transitive runtime dependencies (from the lock file):

| Package | Version | Licence | Pulled in by |
|---|---|---|---|
| anyio | 4.16.0 | MIT | starlette |
| click | 8.5.1 | BSD-3-Clause | uvicorn |
| cloudpickle | 3.1.3 | BSD-3-Clause | joblib |
| h11 | 0.16.0 | MIT | uvicorn |
| idna | 3.21 | BSD-3-Clause | anyio |
| narwhals | 2.30.0 | MIT | scikit-learn, lightgbm |
| python-dateutil | 4.0.0 | BSD-3-Clause (dual Apache-2.0) | pandas |
| threadpoolctl | 3.8.0 | BSD-3-Clause | scikit-learn |
| typing_extensions | 4.16.0 | PSF-2.0 | several |
| tzdata | 2026.6 | Apache-2.0 | pandas |

SQLite (decision log) is part of the Python standard library (public domain).

Development and benchmarking only (never installed in the service image):

| Package | Licence | Use |
|---|---|---|
| lifelines | MIT | Cox / Weibull AFT challengers |
| xgboost | Apache-2.0 | XGBoost AFT challenger |
| scikit-survival | **GPL-3.0-or-later** | RSF benchmark (v1 replica) and metric cross-check tests |
| pytest, httpx | MIT / BSD-3-Clause | tests |
| streamlit | Apache-2.0 | read-only v2 console (`app_v2/`), not in the service image |

Optional adapters, off by default and **not** installed: open_clip_torch
(MIT code; pretrained weights carry their own licences), torch (BSD-3).
Packages rejected for licence reasons: pyiqa (CC BY-NC-SA 4.0), SDV (BSL 1.1)
and alibi (BSL 1.1). See `docs/v2/RESEARCH_MATRIX.md`. Licence data is from
package metadata and project pages; it is not legal advice.
