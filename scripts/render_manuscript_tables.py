#!/usr/bin/env python3
"""Build canonical manuscript metrics SSOT and deterministically render LaTeX tables.

Reads verified machine-readable evidence files in the repository so manuscript
tables never rely on manual copy-paste. Supports --check for CI verification.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import emoji
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import emovis_cli as cli  # noqa: E402


def build_ssot(repo_root: Path) -> dict[str, Any]:
    fc_dir = repo_root / "reports" / "reviewer03" / "evidence" / "four_cell"
    mm = json.loads((fc_dir / "manuscript_metrics.json").read_text(encoding="utf-8"))
    p04 = json.loads((fc_dir / "p04_verification.json").read_text(encoding="utf-8"))

    # Dataset split stats (codepoint detector matching C1/F8)
    splits: dict[str, Any] = {}
    for split_key, csv_name in (("train", "train.csv"), ("val", "val.csv"), ("test", "test.csv")):
        df, targets, _ = cli.load_raw_split(repo_root / "data" / "vigoemotions" / csv_name)
        texts = df["text"].tolist()
        cp_count = sum(1 for t in texts if any(ch in emoji.EMOJI_DATA for ch in str(t)))
        ul_count = sum(1 for t in texts if bool(emoji.emoji_list(str(t))))
        splits[split_key] = {
            "comments": int(len(df)),
            "positives": int(targets.sum()),
            "labels_per_comment": float(targets.sum() / len(df)),
            "codepoint_emoji_comments": int(cp_count),
            "codepoint_emoji_pct": float(100.0 * cp_count / len(df)),
            "unicode_emoji_comments": int(ul_count),
            "unicode_emoji_pct": float(100.0 * ul_count / len(df)),
        }

    # Supplementary single-seed loss comparison (C4_summary.csv + recomputed Test MF1@0.5)
    c4_dir = repo_root / "artifacts" / "historical" / "auxiliary_single_seed" / "c4_losses"
    _, test_y, _ = cli.load_raw_split(repo_root / "data" / "vigoemotions" / "test.csv")
    c4_folder_map = {
        "BCE": ("BCE (unweighted)", c4_dir / "Loss_BCE__seed42" / "test_probs.npy"),
        "WeightedBCE": ("Weighted BCE", c4_dir / "Loss_WeightedBCE__seed42" / "test_probs.npy"),
        "FocalLoss": ("Focal loss", c4_dir / "Loss_FocalLoss__seed42" / "test_probs.npy"),
        "LDAM": ("LDAM+DRW", c4_dir / "Loss_LDAM__seed42" / "test_probs.npy"),
        "DBLoss": ("Distribution-balanced", c4_dir / "Loss_DBLoss__seed42" / "test_probs.npy"),
        "ZLPR": ("ZLPR", c4_dir / "Loss_ZLPR__seed42" / "test_probs.npy"),
        "ASL_Reference": (
            "ASL (reference, seed 42)",
            repo_root / "artifacts" / "verified" / "4a_A2_emovis_mean_asl" / "seed_42" / "test_probs.npy",
        ),
    }
    loss_rows = []
    with (c4_dir / "C4_summary.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["Loss"]
            display_name, probs_path = c4_folder_map[key]
            probs = np.load(probs_path, allow_pickle=False)
            fixed_metrics, _ = cli.compute_exact_metrics(test_y, probs, 0.5)
            loss_rows.append(
                {
                    "loss_key": key,
                    "display_name": display_name,
                    "val_mf1_opt": float(row["Val MF1"]),
                    "test_mf1_opt": float(row["Test MF1"]),
                    "test_mf1_0_5": float(fixed_metrics["macro_f1"]),
                    "test_weak8_mf1": float(row["Weakest 8 MF1"]),
                }
            )

    # Historical C3 and 4A-A3 verified ensemble metrics
    hist_ensembles = {}
    for label, ens_dir in (
        ("historical_c3", repo_root / "artifacts" / "historical" / "c3_historical_ensemble_06329" / "ensemble"),
        ("verified_4a_a3", repo_root / "artifacts" / "verified" / "4a_A3_emovis_mean_asl_cb" / "ensemble"),
    ):
        _, val_y, _ = cli.load_raw_split(repo_root / "data" / "vigoemotions" / "val.csv")
        vp = np.load(ens_dir / "val_probs.npy", allow_pickle=False)
        tp = np.load(ens_dir / "test_probs.npy", allow_pickle=False)
        th = cli.fit_per_class_thresholds_val_only(vp, val_y, source_split="validation")
        fixed_m, _ = cli.compute_exact_metrics(test_y, tp, 0.5)
        tuned_m, _ = cli.compute_exact_metrics(test_y, tp, th)
        hist_ensembles[label] = {
            "mf1_opt": tuned_m["macro_f1"],
            "mf1_fix": fixed_m["macro_f1"],
            "micro_f1": tuned_m["micro_f1"],
            "map": tuned_m["macro_average_precision"],
        }

    return {
        "schema_version": "1.0",
        "source_status": mm["status"],
        "splits": splits,
        "matched_ensembles_test": mm["ensembles_test"],
        "matched_per_seed_test": mm["per_seed_test"],
        "full_test_r3": mm["full_test_r3"],
        "subgroup_r1_p04": mm["subgroup_r1_p04"],
        "subgroup_support": p04["support"],
        "supplementary_c4_losses_seed42": loss_rows,
        "historical_ensembles": hist_ensembles,
    }


def _fmt_signed(val: float, decimals: int = 5) -> str:
    sign = "+" if val >= 0 else "-"
    return f"${sign}{abs(val):.{decimals}f}$"


def _fmt_ci(lo: float, hi: float, decimals: int = 5) -> str:
    s_lo = "+" if lo >= 0 else "-"
    s_hi = "+" if hi >= 0 else "-"
    return f"$[{s_lo}{abs(lo):.{decimals}f},{s_hi}{abs(hi):.{decimals}f}]$"


def render_tables(ssot: dict[str, Any]) -> dict[str, str]:
    tables: dict[str, str] = {}

    # Table 1: Dataset split statistics
    tr, va, te = ssot["splits"]["train"], ssot["splits"]["val"], ssot["splits"]["test"]
    tot_c = tr["comments"] + va["comments"] + te["comments"]
    tot_p = tr["positives"] + va["positives"] + te["positives"]
    tables["tab_data.tex"] = "\n".join(
        [
            "% Auto-generated by scripts/render_manuscript_tables.py from canonical_manuscript_metrics.json",
            r"\begin{table}[t]",
            r"\caption{ViGoEmotions split statistics. The final column reports comments containing at least one emoji codepoint detected by the \texttt{emoji} library (version 2.15.0).}\label{tab:data}",
            r"\centering\small",
            r"\begin{tabular}{lrrrr}",
            r"\toprule",
            r"Split & Comments & Positive labels & Labels/comment & Emoji (\%)\\",
            r"\midrule",
            f"Train & {tr['comments']:,} & {tr['positives']:,} & {tr['labels_per_comment']:.3f} & {tr['codepoint_emoji_pct']:.2f}\\\\",
            f"Validation & {va['comments']:,} & {va['positives']:,} & {va['labels_per_comment']:.3f} & {va['codepoint_emoji_pct']:.2f}\\\\",
            f"Test & {te['comments']:,} & {te['positives']:,} & {te['labels_per_comment']:.3f} & {te['codepoint_emoji_pct']:.2f}\\\\",
            r"\midrule",
            f"Total & {tot_c:,} & {tot_p:,} & {tot_p / tot_c:.3f} & --\\\\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )

    # Table 3: Main results (Published benchmark baselines + Controlled matched configurations)
    cell_display = {
        "C0": "WBCE-Off",
        "C1": "WBCE-On",
        "F7": "ASL+CB-Off",
        "F8": "ASL+CB-On",
    }
    meta = [
        ("C0", "Weighted BCE", "Off"),
        ("C1", "Weighted BCE", "On"),
        ("F7", "ASL+CB", "Off"),
        ("F8", "ASL+CB", "On"),
    ]
    matched_vals = [ssot["matched_ensembles_test"][c] for c, _, _ in meta]
    best_seed = max(e["seed_mean_mf1_opt"] for e in matched_vals)
    best_opt = max(e["mf1_opt"] for e in matched_vals)
    best_fix = max(e["mf1_fix"] for e in matched_vals)
    best_mic = max(e["micro_f1"] for e in matched_vals)
    best_map = max(e["map"] for e in matched_vals)

    def _bm(val: float, best: float) -> str:
        s = f"{val:.4f}"
        return f"\\textbf{{{s}}}" if abs(val - best) < 1e-12 else s

    rows_main = []
    for cell, obj, branch in meta:
        e = ssot["matched_ensembles_test"][cell]
        seed_str = f"${e['seed_mean_mf1_opt']:.4f}\\pm{e['seed_sample_sd_mf1_opt']:.4f}$"
        if abs(e["seed_mean_mf1_opt"] - best_seed) < 1e-12:
            seed_str = f"$\\mathbf{{{e['seed_mean_mf1_opt']:.4f}\\pm{e['seed_sample_sd_mf1_opt']:.4f}}}$"
        rows_main.append(
            f"{cell_display[cell]} & {obj} & {branch} & "
            f"{seed_str} & "
            f"{_bm(e['mf1_opt'], best_opt)} & {_bm(e['mf1_fix'], best_fix)} & "
            f"{_bm(e['micro_f1'], best_mic)} & {_bm(e['map'], best_map)}\\\\"
        )
    tables["tab_main.tex"] = "\n".join(
        [
            "% Auto-generated by scripts/render_manuscript_tables.py from canonical_manuscript_metrics.json",
            r"\begin{table}[t]",
            r"\caption{Main test results on ViGoEmotions. Top block: published single-model benchmark baselines from~\cite{vigoemotion2026} (reported under its original emoji-preserving setup; not paired statistically with our runs). Bottom block: our four controlled matched configurations trained under the shared setup in Table~\ref{tab:hparams}, reporting three-seed mean $\pm$ sample SD ($n-1$ denominator) and three-seed probability ensemble metrics. Best values within the matched block are in bold.}\label{tab:main}",
            r"\centering\small",
            r"\begin{adjustbox}{max width=\textwidth}",
            r"\begin{tabular}{lllccccc}",
            r"\toprule",
            r" & & & Single / Seeds & \multicolumn{4}{c}{Ensemble}\\",
            r"\cmidrule(lr){4-4}\cmidrule(lr){5-8}",
            r"Model / Configuration & Objective & Branch & MF1-opt & MF1-opt & MF1-0.5 & Micro-F1 & mAP\\",
            r"\midrule",
            r"\multicolumn{8}{l}{\textit{Published benchmark baselines~\cite{vigoemotion2026} (single-model test Macro-F1)}}\\ ",
            r"XLM-R Base & -- & -- & 0.5621 & -- & -- & -- & --\\",
            r"PhoBERT-base-v2 & -- & -- & 0.5633 & -- & -- & -- & --\\",
            r"CafeBERT & -- & -- & 0.6117 & -- & -- & -- & --\\",
            r"ViSoBERT (published best) & -- & -- & 0.6150 & -- & -- & -- & --\\",
            r"\midrule",
            r"\multicolumn{8}{l}{\textit{Controlled matched configurations (ours, 3 seeds, shared protocol)}}\\ ",
            *rows_main,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{adjustbox}",
            r"\end{table}",
            "",
        ]
    )

    # Table 4: Paired tests
    metric_label = {"mf1_opt": "MF1-opt", "map": "mAP"}
    contrast_display = {
        "C1-C0": r"WBCE-On $-$ WBCE-Off",
        "F8-F7": r"ASL+CB-On $-$ ASL+CB-Off",
    }
    rows_paired = []
    for r in ssot["full_test_r3"]["results"]:
        contrast_tex = contrast_display[r["contrast"]]
        rows_paired.append(
            f"{contrast_tex} & {metric_label[r['metric']]} & "
            f"{_fmt_signed(r['point_delta'], 5)} & "
            f"{_fmt_ci(r['ci_low'], r['ci_high'], 5)} & "
            f"{r['p_holm']:.4f}\\\\"
        )
    tables["tab_paired.tex"] = "\n".join(
        [
            "% Auto-generated by scripts/render_manuscript_tables.py from canonical_manuscript_metrics.json",
            r"\begin{table}[t]",
            r"\caption{Paired test-row bootstrap for branch-on minus branch-off ensembles. $\Delta$ is the full-test point difference computed before rounding. The 95\% intervals are marginal and $p$-values are two-sided with Holm adjustment over all four tests.}\label{tab:paired}",
            r"\centering\small",
            r"\begin{adjustbox}{max width=\textwidth}",
            r"\begin{tabular}{llccc}",
            r"\toprule",
            r"Contrast & Metric & $\Delta$ & 95\% CI & Holm $p$\\",
            r"\midrule",
            *rows_paired,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{adjustbox}",
            r"\end{table}",
            "",
        ]
    )

    # Table 5: Per-seed results
    by_cell: dict[str, dict[int, float]] = {c: {} for c in ("C0", "C1", "F7", "F8")}
    for rec in ssot["matched_per_seed_test"]:
        by_cell[rec["cell"]][int(rec["seed"])] = float(rec["mf1_opt"])
    rows_seed = [
        f"{cell_display[c]} & {by_cell[c][42]:.4f} & {by_cell[c][1]:.4f} & {by_cell[c][7]:.4f}\\\\"
        for c in ("C0", "C1", "F7", "F8")
    ]
    tables["tab_seed.tex"] = "\n".join(
        [
            "% Auto-generated by scripts/render_manuscript_tables.py from canonical_manuscript_metrics.json",
            r"\begin{table}[t]",
            r"\caption{Matched test Macro-F1 for each seed, using thresholds fitted separately on that seed's validation predictions.}\label{tab:seed}",
            r"\centering\small",
            r"\begin{tabular}{lrrr}",
            r"\toprule",
            r"Configuration & Seed 42 & Seed 1 & Seed 7\\",
            r"\midrule",
            *rows_seed,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )

    # Table 7: Corrected supplementary single-seed loss comparison
    losses = ssot["supplementary_c4_losses_seed42"]
    max_val = max(x["val_mf1_opt"] for x in losses)
    max_topt = max(x["test_mf1_opt"] for x in losses)
    max_t05 = max(x["test_mf1_0_5"] for x in losses)
    max_w8 = max(x["test_weak8_mf1"] for x in losses)
    rows_loss = []
    for x in losses:
        def b(val: float, best: float) -> str:
            s = f"{val:.4f}"
            return f"\\textbf{{{s}}}" if abs(val - best) < 1e-12 else s
        rows_loss.append(
            f"{x['display_name']} & {b(x['val_mf1_opt'], max_val)} & {b(x['test_mf1_opt'], max_topt)} & "
            f"{b(x['test_mf1_0_5'], max_t05)} & {b(x['test_weak8_mf1'], max_w8)}\\\\"
        )
    tables["tab_loss.tex"] = "\n".join(
        [
            "% Auto-generated by scripts/render_manuscript_tables.py from canonical_manuscript_metrics.json",
            r"\begin{table}[t]",
            r"\caption{Exploratory single-seed (seed 42) loss comparison on the fused architecture under a separate evaluation setup. Val MF1-opt and Test MF1-opt report validation-tuned Macro-F1 on the validation and test splits, respectively; Test MF1-0.5 is evaluated at fixed threshold 0.5 on the test probabilities; Weak-8 Test F1 averages test F1 over the eight lowest-F1 labels. DRW denotes deferred re-weighting and ZLPR denotes zero-bounded log-sum-exp pairwise ranking loss.}\label{tab:loss}",
            r"\centering\small",
            r"\begin{adjustbox}{max width=\textwidth}",
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            r"Objective & Val MF1-opt & Test MF1-opt & Test MF1-0.5 & Weak-8 Test F1\\",
            r"\midrule",
            *rows_loss,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{adjustbox}",
            r"\end{table}",
            "",
        ]
    )

    # Table 9: Exploratory subgroup table
    grp_label = {"emoji_present_unicode": "Emoji", "emoji_absent_unicode": "No emoji"}
    rows_sub = []
    for r in ssot["subgroup_r1_p04"]["results"]:
        pair_label = contrast_display[f"{r['treatment']}-{r['baseline']}"]
        rows_sub.append(
            f"{grp_label[r['group']]} ({r['n']:,}) & {pair_label} & "
            f"{r['baseline_macro_f1']:.4f} & {r['treatment_macro_f1']:.4f} & "
            f"{_fmt_signed(r['delta'], 5)} & {r['p_raw']:.4f} & "
            f"{_fmt_ci(r['ci_95_low'], r['ci_95_high'], 5)}\\\\"
        )
    tables["tab_subgroup.tex"] = "\n".join(
        [
            "% Auto-generated by scripts/render_manuscript_tables.py from canonical_manuscript_metrics.json",
            r"\begin{table}[t]",
            r"\caption{Exploratory subgroup Macro-F1 for the matched ensembles. Each row gives the branch-off score, branch-on score, their point difference, a marginal 95\% paired bootstrap interval, and a raw two-sided $p$-value. Scores and differences use the 0--1 scale.}\label{tab:subgroup}",
            r"\centering\small",
            r"\begin{adjustbox}{max width=\textwidth}",
            r"\begin{tabular}{llrrrrc}",
            r"\toprule",
            r"Subset ($n$) & Contrast & Off & On & $\Delta$ & Raw $p$ & 95\% CI\\",
            r"\midrule",
            *rows_sub,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{adjustbox}",
            r"\end{table}",
            "",
        ]
    )
    return tables


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ssot-path",
        type=Path,
        default=REPO_ROOT / "reports" / "final_integration" / "canonical_manuscript_metrics.json",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=REPO_ROOT / "manuscript" / "AMI2027" / "tables_generated",
    )
    parser.add_argument("--check", action="store_true", help="Fail if on-disk SSOT or tables differ.")
    args = parser.parse_args()

    ssot = build_ssot(REPO_ROOT)
    ssot_text = json.dumps(ssot, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    tables = render_tables(ssot)

    if args.check:
        if not args.ssot_path.is_file() or args.ssot_path.read_text(encoding="utf-8") != ssot_text:
            raise AssertionError(f"SSOT drift detected at {args.ssot_path}")
        for name, content in tables.items():
            p = args.tables_dir / name
            if not p.is_file() or p.read_text(encoding="utf-8") != content:
                raise AssertionError(f"Generated table drift detected at {p}")
        print(f"CHECK PASSED: SSOT and {len(tables)} LaTeX tables match exactly.")
        return 0

    args.ssot_path.parent.mkdir(parents=True, exist_ok=True)
    args.ssot_path.write_text(ssot_text, encoding="utf-8")
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    for name, content in tables.items():
        (args.tables_dir / name).write_text(content, encoding="utf-8")
    print(f"Generated SSOT ({args.ssot_path}) and {len(tables)} LaTeX tables in {args.tables_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
