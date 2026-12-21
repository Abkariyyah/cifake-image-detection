# Saved experimental results

These are byte-for-byte copies of selected records and figures from the verified Colab exports. They are provided so the main findings can be inspected without downloading the full experiment archives. The original exports, including manifests, predictions, logs, all figures, and both CNN checkpoints, remain separate from Git.

- `dataset_audit.json` records the seed-42 split, duplicate exclusions, and manifest hashes. Its `/kaggle/input/...` data root is the historical Colab/Kaggle mount, not a required local path.
- `baseline_original_run.json` records the 1,000-iteration convergence warning; `baseline_selected_run.json` records the converged 2,000-iteration run.
- `cnn_initial_*`, `cnn_adjusted_*`, and `dropout_adjustment.json` record both training histories and the validation-driven dropout change.
- `final_selection.json` names the validation-selected models and their SHA-256 hashes. `validation_metrics.json` and `official_test_metrics.json` contain the saved metrics and confusion matrices for all five conditions.
- `figures/` contains the four EDA figures and official-test robustness comparison. The final report also includes clean confusion matrices, loss curves, and error examples.

The selected inference files are in [`models/`](../models/). Their hashes match `final_selection.json`:

| Model | File | SHA-256 |
| --- | --- | --- |
| CNN, dropout 0.6, epoch 14 | `models/selected_cnn.pt` | `bb688cc01ffad67e0f5179ee78a0e3671251c3ca94811d91c0ee362389f666b8` |
| Converged logistic regression | `models/selected_baseline.joblib` | `9493e1f19531fe04d53a9fa5ec79d603ccd3312dd2f9cb2e603a95f8a5fb3024` |

For a full integrity check, obtain the three original export ZIPs described in the root [README](../README.md) and run `scripts/verify_final_artifacts.py`. The small copies here do not replace that audit.
