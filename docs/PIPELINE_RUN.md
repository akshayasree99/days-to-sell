# Pipeline run record

- Mode: **standard**
- Seed: `42`
- Inventory rows: `6000`
- Tuning skipped: `False`
- Results from fast mode are not headline results.

## Stage timings

| Stage | Seconds |
|---|---:|
| generate | 0.08 |
| fair_value | 2.81 |
| train_and_tune | 1459.31 |
| crossfit | 72.25 |
| explain | 302.88 |
| fix | 24.21 |
| validate | 42.15 |
| console_export | 8.18 |

## Output hashes

| Path | Bytes | SHA-256 |
|---|---:|---|
| `data/console/manifest.json` | 2532 | `0c7958c2854d9567be2fb8106a0d8581bf8e5826bf6f5f7073e5c2d6f0d49466` |
| `data/console/model_health.json` | 5037 | `f342ce53fbbb69ca8513b58befb4872fd8d7bc9e3806ef721b9969a8f427653d` |
| `data/console/network_gaps.json` | 3587 | `4c76df9bd2e4e5553dd8762ccbb7c3c35cb5c5e1cea2bce584fd1772fb5bbf89` |
| `data/console/survival_curves.parquet` | 458418 | `20bdeef92f272c6b40406446599f04b4017ff601d457c427c7cc83159443c545` |
| `data/console/units.parquet` | 201561 | `fc9a2b0decaf7c21f0839537bb619eb5ffa33bf0fe4d69658aaeba96439a39e4` |
| `data/processed/crossfit_features.parquet` | 145800 | `8af3445962f4e39adfaf2b34eb115d1b95a101b36f8f1a6ad24cc72ea1f23e5a` |
| `data/processed/explanations.json` | 2093873 | `92dc6ecd44966a104bf7d73ab737812df30f64fdb3dc0009dc05b56c350956aa` |
| `data/processed/explanations.parquet` | 377392 | `00f4b4388e6eed23bf63ff12b1569feeedc4f5a2ece5ea5f804f1f9920231af7` |
| `data/processed/fix_plans.json` | 432489 | `530a13f175302305d6f7378191175786110e2af608dfe41c826870b6a4b7209c` |
| `data/processed/fix_plans.parquet` | 66148 | `4dc867e8ccff7d32cd379edb6a11a8c0ac2c27077f0cffdf94fec0eb8cde32b6` |
| `data/processed/folds.parquet` | 43917 | `1a05e5b4dbb963278f2a400adddbf9f688e2805edef0b8cf260f6dd9ce707060` |
| `data/processed/peer_fallbacks.json` | 3 | `37517e5f3dc66819f61f5a7bb8ace1921282415f10551d2defa5c3eb0985b570` |
| `data/processed/stall_flags.parquet` | 48382 | `a7580b7c8c116db0484d07520ea03699985ad1f26ba4138afb1af7bc31e8c2e0` |
| `data/processed/stall_flags_oof.parquet` | 91263 | `a641e1f26115a16a8d4fe1d09f9f68f7a1bce2190b1ea145158bf3877b2421df` |
| `data/raw/ground_truth.json` | 368195 | `e69d0578c417c5f6c3af85922920d6f9e43d6a36360be64603695531778fd0be` |
| `data/raw/ground_truth_nonlinear.json` | 368647 | `a8b82b1973c845963d30a74d418668b61cf898fc9ebb2704e00b7e54db1cf336` |
| `data/raw/inventory.parquet` | 421208 | `ad12016beb2f51ead504043a4ad60bbe88c010d7962f3c92b0c75c4c052c8b6f` |
| `data/raw/inventory_nonlinear.parquet` | 421121 | `2ba2a924605dc8bc2722e165f0b5cd469a4721e94d7914ccc52ee611e6f61bcf` |
| `docs/figures/attribution_validation.png` | 203321 | `cdfb20bc55bf46e257ce8dc6aaea0857b7c1599d95cff54c599b897a00a358bc` |
| `docs/figures/bucket_mix.png` | 38328 | `ea22c954a111c9566d77b3995f94f3c0be51b232948a35f4f05ab58b61581794` |
| `docs/figures/calibration.png` | 78936 | `1a09bf263c836b104556635f2ede8fa5e67dc08108e73f9ae81236f176d86806` |
| `docs/figures/counterfactual_sanity.png` | 81610 | `c8b0996df0360e25000b8ee2c31186b489e58c0b0ebd2ea08fd9c88dcc27ffad` |
| `docs/figures/survival_examples.png` | 88656 | `426e76144a09d7725b4af68cf280aa2a619dcff9c1048d60d03ceda30b902663` |
| `models/counterfactual_sanity.json` | 4442 | `15539e7fa70a17df5736be548eac82df2b2792261d7c6c0ae5063897998b72d6` |
| `models/cox_tuned.joblib` | 465925 | `b1ab5c84b5e385a02913cc40745c50aee269eed20ce5ae97969969756c561dac` |
| `models/explanation_validation.json` | 99246 | `d52f6516c0b2e8798f9343bf40cbe8809f3dbfba1cde4728b9ba20391c42a5bd` |
| `models/fair_value.joblib` | 560847 | `f47a6999a8e0f24c179e2bd51bac6b8ad4bb25e8c4c2daff5f3fc3daa4bfb2d4` |
| `models/fix_benchmark.json` | 70803 | `373b2bdb100fa780600efd938e8dbcb53ecb0a5be51cfba5e9a05a965eeed739` |
| `models/fix_summary.json` | 18503 | `a50b9e959034ea818e91242f9e1d2a8dbf2f70b9e1082b7cebd2785359ee57fe` |
| `models/fix_validation.json` | 471513 | `ebb3b609784f8543aaa41972213f36a61cc1ca392b3d2e76c54c9e12019b7e7c` |
| `models/metrics.json` | 7760 | `566924d6ae05572f4c024581ccd888dbec3da907080513e64fb8a433e0a89061` |
| `models/nonlinear_stress_metrics.json` | 1273 | `979b4d4392bdca03bd83e163513661edddac01182da53bdecce66fd16fc56166` |
| `models/oof_stall_metrics.json` | 423 | `48ad947197fac0ff409de628db264867938c6a59e2c1f1871ea1ac9b5bc5aef5` |
| `models/rsf.joblib` | 35845437 | `6876ab5a4048d65daee89abac9ff59d73b18db85c6303128ad724dd53086f6ed` |
| `models/rsf_cv/fold_0.joblib` | 36878070 | `5959e5f5e30d98f6bdb6cb9af535d47f85d42aee5d4370d3a723cdf51777577e` |
| `models/rsf_cv/fold_1.joblib` | 37258313 | `c28b8ce26ea55ed0d2640349b63466a5bccafbe586f800583bc428573448f569` |
| `models/rsf_cv/fold_2.joblib` | 36718788 | `1d26de1662a1ea7698456ad31eede592b829fa6c783abb27e4ce9bfbfbb6fb46` |
| `models/rsf_cv/fold_3.joblib` | 36855624 | `79d7061d8bc4545dce4a9f0e0ae90543b20a127033900cdfaa1d9d02aed33612` |
| `models/rsf_cv/fold_4.joblib` | 36774289 | `f91467cbf9f2d64a4bac9167758c028a7c31bfdbef55edc96ee6d4e7e53f3a4a` |
| `models/rsf_old.joblib` | 44537852 | `5e67194dd373d8b4f9b8664dfc0bce4079b6a27650728f7bf03482b363aa4724` |
| `models/seed_robustness.json` | 6650 | `074c009806ad6409a118eec99d34b21f0854b6f3361cb31bb1e896484398bf77` |
| `models/stall_comparison.json` | 749 | `a8253957eebe7b3b249163f80528b4e6d9f09d3345071c7a8853c078114db0f0` |
| `models/stall_flags_phase2_old.parquet` | 48352 | `752368f5ee2f19cf19d4e38208c00b2bd7b69adbf71cc924a0ca32441562e7da` |
| `models/temporal_backtest.json` | 27719 | `020fda64de33934ba173364c89e031d6b2faeb3c88ff4fe732dbd8f3a5f0fe64` |
| `models/test_predictions.parquet` | 190406 | `74f1f86e96cee8953c03f8666a4e406965847d474dcb32c0fa5acbf627f7d5b9` |
| `models/tuning_log.json` | 30087 | `6ade85015d1e9cbc812d5d31a57dbc862143b1934bc1c1c9ea40cbb01dd2f673` |
