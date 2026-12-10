# Days-to-Sell Anomaly Explainer (F3)

> **v2 (production track) lives in `dts/`.** It is a rebuilt Days-to-Sell service:
> a competing-risk landmark survival GBM (retail sale vs wholesale) with
> time-varying data, a forward-looking stall rule with a WATCH tier,
> peer-contrast explanations with a photo audit, and fix tasks gated by a
> structural what-if, causal evidence and ROI, ranked within each dealer's
> capacity, with a randomized holdout. It ships as signed bundles, an API
> (SQLite decision log), a batch job, monitoring and a read-only console.
>
> ```bash
> pip install -r requirements-v2.txt
> export DTS_BUNDLE_SIGNING_KEY=...   # synthetic demo: dts.serve.bundle.TEST_SIGNING_KEY
> python -m dts.pipeline all          # simulate → backtest → build/gate/sign/promote → validate-fix → ceiling → stress
> python -m pytest -q tests/v2
> streamlit run app_v2/console.py     # after: python -m dts.serve.batch demo --as-of 2026-01-01 --explain
> ```
>
> Start with [docs/v2/ARCHITECTURE.md](docs/v2/ARCHITECTURE.md). The other v2 docs:
>
> - [RESULTS](docs/v2/RESULTS.md)
> - [PRODUCTION_READINESS](docs/v2/PRODUCTION_READINESS.md)
> - [RUNBOOK](docs/v2/RUNBOOK.md)
> - [DATA_CONTRACT_V2](docs/v2/DATA_CONTRACT_V2.md)
> - [RESEARCH_MATRIX](docs/v2/RESEARCH_MATRIX.md)
> - [SLIDE_CHANGES](docs/v2/SLIDE_CHANGES.md)
>
> The v1 prototype below (`src/`) is kept unchanged for comparison.

A synthetic hackathon prototype for used-car inventory: estimate **when** a
vehicle may stall, explain **which listing factors** distinguish it from
comparable on-time vehicles, and identify **which non-price fixes** are
predicted to help enough to merit review. The console is a read-only view over
precomputed outputs. Synthetic metrics are demonstrations, not real-world
accuracy claims.

> **What this prototype does and does not show**
>
> - It has not been validated on real dealer data.
> - Fix recommendations are not causal claims.
> - The slide's header gaps are not reproduced.
> - Cox slightly outperforms RSF on this Weibull-generated data and is used as
>   a cross-check.
> - The autoencoder backup was not built.

## Architecture

```text
Synthetic inventory (sold + right-censored)
                  |
                  v
        DETECT: RSF survival risk
                  |
                  v
 EXPLAIN: matched on-time peers + group attribution
                  |
                  v
 FIX: enumerate non-price edits; RSF/Cox safety gate
                  |
                  v
 Offline export (Parquet/JSON) ---> Read-only Streamlit console
```

The asking price is never editable. `avg_daily_views` is excluded as a
post-listing mediator. Fix savings are model estimates, not promises or causal
effects.

## Quick start

Use Python 3.11+ on CPU:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the full 6,000-row pipeline (including tuning) and test it:

```bash
python -m src.pipeline run_all --seed 42
python -m pytest -q
```

For a reduced-tree, 1,500-row smoke run only:

```bash
python -m src.pipeline run_all --seed 42 --fast
```

Fast-mode outputs are smoke-only and must not be used as headline results.
`--skip-tune` reuses a saved non-smoke configuration; it is intended for the
seed study:

```bash
python -m src.validate_seeds --seeds 11 22 33 44 55 --skip-tune
python -m src.detect.backtest
```

Launch the dashboard after a successful pipeline run:

```bash
streamlit run app/dashboard.py --server.headless true
```

The pipeline records stage timings and output SHA-256 hashes in
[`docs/PIPELINE_RUN.md`](./docs/PIPELINE_RUN.md).

## Results (synthetic)

### Headline results: five-seed aggregate

This is the headline results table; values are mean ± sample standard
deviation across seeds 11, 22, 33, 44, and 55. Full results and the decision
gate are in [`docs/SEED_ROBUSTNESS.md`](./docs/SEED_ROBUSTNESS.md).

| Metric | Mean ± SD | Min–max |
|---|---:|---:|
| RSF IPCW C-index | 0.6933 ± 0.0152 | 0.6734–0.7153 |
| RSF integrated Brier score | 0.1608 ± 0.0047 | 0.1528–0.1649 |
| Cox IPCW C-index | 0.7077 ± 0.0107 | 0.6936–0.7221 |
| Cox integrated Brier score | 0.1548 ± 0.0041 | 0.1488–0.1595 |
| OOF stall flag rate | 8.65% ± 0.59 pp | 8.01–9.28% |
| OOF stall precision | 71.20% ± 4.02 pp | 66.97–75.69% |
| OOF stall recall | 68.37% ± 3.33 pp | 64.84–73.00% |
| QUEUE_FIX count | 87.4 ± 8.8 | 80–102 |
| QUEUE_FIX_AND_REVIEW count | 7.4 ± 1.5 | 6–9 |
| REVIEW count | 110.0 ± 11.8 | 101–130 |
| QUEUE_FIX false-comfort rate | 26.29% ± 5.07 pp | 19.61–31.46% |
| Closability recall | 70.58% ± 3.66 pp | 65.71–75.40% |
| Selected RSF/true savings ratio | 0.783 ± 0.082 | 0.683–0.883 |
| Price top-bucket share (RSF) | 25.97% ± 4.18 pp | 22.92–32.66% |
| Price top-bucket share (true) | 26.69% ± 1.72 pp | 24.31–28.65% |
| Region KM-median gap (days) | 9.4 ± 2.1 | 6–11 |
| Price-band KM-median gap (days) | 43.4 ± 1.1 | 42–45 |

Seed decision gate: **PASS**; no defaults changed. These synthetic results do
not reproduce the slide's network-gap figures and do not establish real-world
performance.
Across the five seeds, Cox had a higher mean IPCW C-index and lower mean IBS
than RSF; RSF remains the configured model, so this is a reason to review model
selection rather than to claim RSF superiority.

### One run: seed 42 (not the headline result)

The following values all come from the same standard run (`seed=42`, `n=6,000`),
written on 2026-12-01. Stage timings and output hashes are in
[`docs/PIPELINE_RUN.md`](./docs/PIPELINE_RUN.md); the console bundle manifest is
[`data/console/manifest.json`](./data/console/manifest.json). Inventory SHA-256:
`ad12016beb2f51ead504043a4ad60bbe88c010d7962f3c92b0c75c4c052c8b6f`.

| Metric | Seed-42 result |
|---|---:|
| Held-out RSF IPCW C-index / IBS | 0.690 / 0.173 |
| Held-out Cox IPCW C-index / IBS | 0.707 / 0.164 |
| OOF unsold / flagged units | 2,377 / 186 (7.82%) |
| OOF stall precision / recall | 72.04% / 63.51% |
| Fix decisions: QUEUE_FIX / QUEUE_FIX_AND_REVIEW / REVIEW | 91 / 8 / 87 |
| QUEUE_FIX false-comfort (post-hoc) | 35.16% |
| Combined queued false-comfort (post-hoc) | 38.38% |
| Oracle closability recall (post-hoc) | 74.23% |
| Region KM-median gap | 12 days (Southwest 71; Northeast 83) |
| Price-band KM-median gap | 47 days (<= -5%: 59; >= +5%: 106) |

Seed-42 numbers changed slightly between two full regenerations (196 vs 186 flagged units); the cause was not isolated because earlier artifacts were overwritten. Headline claims use the five-seed aggregate.
The 196 figure is from the earlier overwritten run; 186 is the current standard
seed-42 run above.

These are synthetic measurements, not real-world performance claims. Earlier
Phase 5 console outputs also reported a 49-day price-band gap; that figure is
superseded by this refit. Removing the ground-truth fair-price correlation from
the training module changed an evaluation-only metric, not model inputs. The
recorded standard pipeline regenerated the seed-42 inventory and refit/re-tuned
the models, so the current outputs are a new run; a matching seed alone does
not establish that the old generator bytes and model configuration were
identical. The flagged count depends on regenerated OOF fair-value and survival
predictions. The price-band gap also uses cross-fitted fair-value
`price_position` from [`crossfit.py`](./src/detect/crossfit.py), so refitting
that model can move units between price bands; the raw inventory seed alone
does not freeze that calculation.

## Additional limitations and implementation notes

- No real dealer data or real-world outcome validation.
- The slide's dealer-to-dealer and price-band header values are not reproduced;
  the synthetic generator has no dealer dimension; on seed 42 the region gap
  was 12 days and the price-band gap 47 days. The price-band calculation uses
  cross-fitted fair-value estimates and can shift after refitting. Price
  position is a strong driver by design.
- The price-led review path is only unit-tested as a decision branch.
- The $50 per effort point conversion is an **ASSUMPTION**; a dealership must
  provide a real cost.
- Per-car explanations are noisy; top-bucket peer agreement is imperfect.
- The PIL photo score is a synthetic heuristic, not a CNN. Exact group-Shapley
  is used instead of the SHAP library; exact action enumeration is used
  instead of DiCE.
- The optional autoencoder and Trust Gap photo-survey chart were not built.
- Predicted Fix savings are not causal; validating them requires a real-world
  backtest and an A/B test.
- `scikit-survival` is GPL-3.0-or-later; get a licence review before product
  distribution or combining this prototype into a shipped product. See
  [third-party notices](./docs/THIRD_PARTY.md); this is not legal advice.

## Repository map

| Path | Purpose |
|---|---|
| `src/common/` | Shared schema, synthetic generator, fair-value model, and real-data loader |
| `src/detect/` | Survival training, tuning, cross-fitting, stall scoring, and temporal backtest |
| `src/explain/` | Peer selection, exact group attribution, and narrative generation |
| `src/fix/` | Non-price action enumeration, solver, post-hoc validation, and informational benchmark |
| `src/console/` | Offline export, model-health aggregates, and network-gap summaries |
| `src/pipeline.py` | One-command end-to-end orchestration |
| `app/` | Read-only Streamlit console |
| `tests/` | Unit and integration smoke tests |
| `config.yaml` | Model thresholds, action space, and explicit cost assumptions |

## Contracts and audits

- [Data contract](./docs/DATA_CONTRACT.md)
- [Slide claim audit](./docs/SLIDE_CLAIM_AUDIT.md)
- [Number consistency audit](./docs/NUMBER_AUDIT.md)
- [Temporal backtest protocol and results](./docs/BACKTEST.md)
- [Real-data adapter](./docs/REAL_DATA_ADAPTER.md)
- [Direct dependencies and license metadata](./docs/THIRD_PARTY.md)
- [Streamlit run guide](./app/README.md)
