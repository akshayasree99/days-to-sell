# Direct dependencies and licenses

Versions below match the direct pins in `requirements.txt`. License names were
read from the installed package metadata; consult each distribution's bundled
license text and the package's official notices before redistribution.

| Package | Version | License metadata |
|---|---:|---|
| joblib | 1.6.0 | BSD-3-Clause |
| matplotlib | 3.10.8 | Python Software Foundation License |
| numpy | 2.4.6 | BSD-3-Clause, 0BSD, MIT, Zlib, CC0-1.0 |
| pandas | 3.1.2 | BSD-3-Clause |
| Pillow | 13.0.0 | MIT-CMU |
| plotly | 7.2.0 | MIT |
| pyarrow | 26.0.1 | Apache-2.0 |
| pytest | 9.2.0 | MIT |
| PyYAML | 6.0.4 | MIT |
| scikit-learn | 1.9.1 | BSD-3-Clause |
| scikit-survival | 0.28.0 | GPL-3.0-or-later |
| scipy | 1.17.1 | BSD |
| streamlit | 1.67.0 | Apache-2.0 |
| xgboost | 3.2.0 | Apache-2.0 |

`scikit-survival` is GPL-3.0-or-later. That is acceptable for this hackathon
and portfolio prototype; before shipping it as part of a product or combined
work, obtain a licence review. This note is informational, not legal advice.

`dice-ml`, `shap`, and `lightgbm` were removed after scanning `src/`, `app/`,
and `tests/` for imports and use. The project computes exact group-Shapley
values itself and uses exact action enumeration; it does not depend on SHAP or
DiCE. These are direct dependencies only; pip resolves transitive packages
from their pinned parent distributions.

The reference directories are excluded from this project, not imported or
copied. Reference-repository licensing is not represented as a runtime
dependency; no files are copied from those repositories.
