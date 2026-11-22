# Legacy Outputs Directory (Reorganized)

All historical, verified, and quarantined experiment outputs previously under `outputs/`
have been organized into `artifacts/` with standardized names:

- `artifacts/verified/` — Verified 4A seed bundles and 3-seed ensembles
- `artifacts/historical/` — Preserved Historical C3 Ensemble (`0.6329`), legacy CSV reports (`c1`-`c4`), auxiliary single-seed runs, and Strategy B prelaunch evidence
- `artifacts/quarantine/` — Quarantined duplicates, mismatched ensembles, stale pre-`2ee0104` audits, underfit `final_evaluation` runs, and temporary debug files

See `reports/repository_audit/CLEANUP_MANIFEST.md` for every exact source-to-destination mapping and rollback instructions.
