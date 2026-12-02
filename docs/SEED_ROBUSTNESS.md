# Multi-seed synthetic robustness

Five-seed results; each seed regenerates inventory and fold assignment. Values are synthetic and not real-world accuracy estimates.

| Metric | Mean | SD | Min | Max |
|---|---:|---:|---:|---:|
| rsf_ipcw_c_index | 0.6933 | 0.0152 | 0.6734 | 0.7153 |
| rsf_ibs | 0.1608 | 0.0047 | 0.1528 | 0.1649 |
| cox_ipcw_c_index | 0.7077 | 0.0107 | 0.6936 | 0.7221 |
| cox_ibs | 0.1548 | 0.0041 | 0.1488 | 0.1595 |
| oof_stall_flag_rate | 0.0865 | 0.0059 | 0.0801 | 0.0928 |
| oof_stall_precision | 0.7120 | 0.0402 | 0.6697 | 0.7569 |
| oof_stall_recall | 0.6837 | 0.0333 | 0.6484 | 0.7300 |
| n_queue_fix | 87.4000 | 8.8204 | 80.0000 | 102.0000 |
| n_queue_fix_and_review | 7.4000 | 1.5166 | 6.0000 | 9.0000 |
| n_review | 110.0000 | 11.7686 | 101.0000 | 130.0000 |
| queue_fix_false_comfort | 0.2629 | 0.0507 | 0.1961 | 0.3146 |
| closability_recall | 0.7058 | 0.0366 | 0.6571 | 0.7540 |
| selected_rsf_true_savings_ratio | 0.7832 | 0.0819 | 0.6832 | 0.8832 |
| price_top_share_rsf | 0.2597 | 0.0418 | 0.2292 | 0.3266 |
| price_top_share_true | 0.2669 | 0.0172 | 0.2431 | 0.2865 |
| region_gap_days | 9.4000 | 2.0736 | 6.0000 | 11.0000 |
| price_band_gap_days | 43.4000 | 1.1402 | 42.0000 | 45.0000 |

Decision gate: **PASS**.
- Defaults changed: no.
