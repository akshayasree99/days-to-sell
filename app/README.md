# Read-only retention console

The Streamlit console displays the precomputed synthetic Detect, Explain, and
Fix outputs. It does not load fitted models or access per-unit ground truth.
The permanent banner identifies all outputs as model estimates, not guarantees.

From the project root, generate the aggregate OOF stall metrics and console
bundle, then start Streamlit:

```bash
python -m src.detect.validate_oof_stalls
python -m src.console.export
streamlit run app/dashboard.py
```

Use `--server.headless true` for a headless server. The app expects the
precomputed model, explanation, fix, and calibration artifacts documented in
[`../docs/DATA_CONTRACT.md`](../docs/DATA_CONTRACT.md). Run `pytest -q` from
the project root to execute the console bundle and Streamlit AppTest checks.

The pages are Overview, Stalled Units Queue, Unit Diagnosis, and Model Health &
Trust. All inventory and outcomes are synthetic; the dashboard is a prototype,
not a real-world performance claim.
