#!/usr/bin/env python3
"""LaTeX tables of the second revision, generated from ``results/summaries``.

table_newsources.tex         Table 6    new data sources, forecast level
table_s_population.tex       Table S16  gated and ungated ContextGuard by population
table_s_baseline.tex         Table S17  calibration baseline and deployed fallback
table_s_estimators.tex       Table S18  ContextGuard and the gated classical estimators by dataset
table_s_healthy.tex          Table S19  forecasts of the healthy channels
table_s_newsources.tex       Table S20  new data sources, gate and reconstruction per channel
table_s_newsources_est.tex   Table S21  new data sources, gate effect and classical estimators
table_s_helix_budget.tex     Table S22  HELIX with the extended training budget
table_s_depcal.tex           Table S23  gate calibrated against the deployed fallback
table_s_rowspenalty.tex      Table S24  rows versus penalty
table_s_helix_new.tex        Table S25  HELIX beyond the primary configurations

The per-channel gate table of the first revision (``table_s_gate.tex``, test ratios against the deployed
fallback) is written by ``analysis/tables.py``.
"""

from __future__ import annotations

from shared import FIRST_TWO, FORECASTERS, HELDOUT, NAMES, NEW_NAMES, PRIMARY, RESULTS, geo, read, read_json

OUT = RESULTS / "tables"
RESIZE = "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{"
LABELS = {**NAMES, **NEW_NAMES}


def f2(x: float) -> str:
    return f"{x:.2f}".replace("-", "$-$")


def signed(x: float) -> str:
    return f"{x:+.2f}".replace("-", "$-$")


def ci(c) -> str:
    return f"[{f2(c[0])}, {f2(c[1])}]"


def tabular(caption: str, label: str, columns: str, header: str, rows: list[str], *, place="H", setup="") -> str:
    return (
        f"\\begin{{table}}[{place}]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\small\n{setup}"
        f"{RESIZE}\\begin{{tabular}}{{{columns}}}\n\\toprule\n{header}\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    )


def newsources() -> str:
    d = read("new_sources.json")
    rows = []
    for src, name in NEW_NAMES.items():
        g = d["gates"][src]
        for i, (model, model_name) in enumerate(FORECASTERS.items()):
            f, r = d["forecast"][f"{src}|{model}"], d["recovery"][f"{src}|{model}"]
            lead = f"{name} & {g['active']}/{len(g['g'])}" if i == 0 else " & "
            rows.append(
                f"{lead} & {model_name} & {f2(f['mse']['change'])} & {f2(f['mae']['change'])} & "
                f"{f2(f['quantile_loss']['change'])} & {f['mse']['wins']}/{f['mse']['n']} & "
                f"{r['recovered_percent']:.0f} \\\\"
            )
        rows.append("\\addlinespace")
    caption = (
        "New data sources: ContextGuard relative to topology (geometric change over 10 cells per row; negative "
        "favors ContextGuard), MSE wins, and the recovered share (Rec.) of the dropout-induced MSE increase. "
        "Active: channels activated by the training-only gate. The PM10 and NO$_2$ networks were added to confirm "
        "the healthy-channel effect of Section~5.9 on fresh data."
    )
    header = "Source & Active & Forecaster & MSE (\\%) & MAE (\\%) & QL (\\%) & Wins & Rec. (\\%) \\\\"
    return tabular(caption, "tab:newsources", "llcrrrrr", header, rows[:-1], place="t")


def population() -> str:
    d = read("reanalyses.json")["populations"]
    rows = []
    for pop, label, n in (
        ("severity1", "10\\% dropout (severity 1)", 80),
        ("severity3", "50\\% dropout (severity 3)", 80),
        ("all", "All primary cells", 160),
    ):
        for loss, loss_name in (("mse", "MSE"), ("mae", "MAE"), ("quantile_loss", "QL")):
            u, g, e = (d[pop][loss][k] for k in ("ungated_vs_topology", "gated_vs_topology", "gated_vs_ungated"))
            first = loss == "mse"
            rows.append(
                f"{label if first else ''} & {n if first else ''} & {loss_name} & {f2(u['change'])} & {u['losses']} & "
                f"{f2(g['change'])} & {g['losses']} & {f2(e['change'])} {ci(e['ci'])} \\\\"
            )
        rows.append("\\addlinespace")
    caption = (
        "Gated and ungated ContextGuard on each population of primary cells. Changes are geometric and relative to "
        "topology (ungated, gated) or to ungated ContextGuard (gate effect, with dataset-cluster 95\\% interval); "
        "``lost'' counts cells in which repair is worse than topology. Section~5.3 of the R1 manuscript reported "
        "the 50\\% rows, Table~3 the all-cell rows."
    )
    header = "Population & Cells & Loss & Ungated (\\%) & Lost & Gated (\\%) & Lost & Gate effect (\\%) \\\\"
    return tabular(caption, "tab:s-population", "llrrrrrl", header, rows[:-1])


def baseline() -> str:
    cal = read("calibration_baseline.json")["configurations"]
    rec = read("reconstruction.json")
    gate = read_json("gate_validation.json")
    rows = []
    for key in (*NAMES, *FIRST_TWO):
        c = cal[key]
        if key in NAMES:  # test contexts of the dropout cells (Chronos-2 runs)
            ratios = gate["primary" if key in PRIMARY else "heldout"]["test_context_reconstruction"]["ratios"]
            units = [v for u, v in ratios.items() if u.split("|")[0] == key]
        else:  # one channel removed over the whole context of every test window
            units = list(rec[key]["ratio_to_fallback"].values())
        test = f"{sum(v < 1 for v in units)}/{len(units)} & {geo(units):.3f}" if units else "-- & --"
        active = (
            f"{c['max_abs_weight_difference']:.3f} & {c['max_deployed_error_ratio']:.3f}" if c["active"] else "-- & --"
        )
        rows.append(
            f"{LABELS[key]} & {c['channels']} & {c['active']} & {c['decisions_agree']}/{c['calibrated_channels']} & "
            f"{c['max_abs_mu']:.3f} & {active} & {test} \\\\"
        )
        if key in (PRIMARY[-1], HELDOUT[-1]):
            rows.append("\\midrule")
    caption = (
        "Calibration baseline and deployed fallback (Section~3.3, Proposition~3). $|\\mu_j|$: offset of the "
        "fit-segment mean from the training-prefix mean in standardized units (largest over channels); agree: "
        "channels whose activation decision is the same when the gate is calibrated against the deployed fallback; "
        "$|\\tilde a-\\widehat a|$: largest weight difference over active channels; deployed ratio: largest "
        "calibration error of the deployed repair relative to the deployed fallback over active channels; test: "
        "active channels whose test-context reconstruction beats the deployed fallback and their geometric mean "
        "error ratio (Chronos-2 cells). Blocks: primary configurations, held-out configurations, and the two new "
        "sources (for which the test columns use one channel removed over the whole context of every test window, "
        "Section~5.9)."
    )
    header = (
        "Dataset & $C$ & Active & Agree & $\\max|\\mu_j|$ & $|\\tilde a-\\widehat a|$ & Deployed ratio & Test & "
        "Test ratio \\\\"
    )
    return tabular(caption, "tab:s-baseline", "lrrrrrrrr", header, rows, setup="\\setlength{\\tabcolsep}{4pt}\n")


def estimators() -> str:
    d = read("reanalyses.json")["estimators_by_dataset"]
    rec = read("reconstruction.json")
    rows = []
    for key in NAMES:
        r = d["primary" if key in PRIMARY else "heldout"]["datasets"][key]
        t = d["tirex"]["datasets"].get(key)
        rel = rec[key]["relative_to_contextguard"]
        rows.append(
            f"{NAMES[key]} & {r['channels']} & {r['ridge_lambda']:g} & {r['lw_shrinkage']:.4f} & "
            f"{f2(r['ridge_gated'])} & {f2(r['lw_gated'])} & "
            + (f"{f2(t['ridge_gated'])} & {f2(t['lw_gated'])}" if t else "-- & --")
            + f" & {rel['ridge']:.2f} & {rel['lw']:.2f} \\\\"
        )
        if key == PRIMARY[-1]:
            rows.append("\\midrule")
    caption = (
        "ContextGuard and the gated classical estimators by dataset. $\\lambda$: ridge penalty selected by "
        "chronological validation inside the fit segment (ContextGuard uses $10^{-3}$); LW: Ledoit--Wolf shrinkage "
        "intensity. Forecast columns: geometric MSE change of gated ContextGuard relative to gated ridge and gated "
        "Ledoit--Wolf (negative favors ContextGuard), pooled over the forecasters of each set (Chronos-2 and "
        "TimesFM 2.5 on the primary configurations, 20 cells; all three on the held-out configurations, 30 cells) "
        "and for TiRex on the primary configurations (10 cells). Reconstruction columns: error of each estimator "
        "relative to ContextGuard on test contexts with one channel removed over the whole context (geometric mean "
        "over channels)."
    )
    header = (
        " & & & & \\multicolumn{2}{c}{All forecasters} & \\multicolumn{2}{c}{TiRex (primary)} & "
        "\\multicolumn{2}{c}{Reconstruction} \\\\\n\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\n"
        "Dataset & $C$ & $\\lambda$ & LW & vs ridge & vs LW & vs ridge & vs LW & ridge & LW \\\\"
    )
    return tabular(caption, "tab:s-estimators", "lrrrrrrrrr", header, rows, setup="\\setlength{\\tabcolsep}{3.5pt}\n")


def healthy() -> str:
    d = read("reanalyses.json")["healthy_channels"]
    rows = []
    for name, label in (("primary", "Primary"), ("heldout", "Held-out"), ("tirex", "Primary")):
        for model, model_name in FORECASTERS.items():
            if model in d[name]:
                x = d[name][model]
                rows.append(
                    f"{label} & {model_name} & {x['mse']['n']} & {f2(x['mse']['change'])} {ci(x['mse']['ci'])} & "
                    f"{f2(x['quantile_loss']['change'])} {ci(x['quantile_loss']['ci'])} & {x['mse']['ties']} \\\\"
                )
    caption = (
        "Forecasts of the healthy channels (channels not dropped in a cell): geometric change of their MSE and "
        "quantile loss under ContextGuard relative to topology, with dataset-cluster 95\\% intervals; ``identical'' "
        "counts cells whose healthy-channel losses are exactly equal."
    )
    return tabular(
        caption, "tab:s-healthy", "llrlll", "Set & Forecaster & Cells & MSE (\\%) & QL (\\%) & Identical \\\\", rows
    )


def newsources_channels() -> str:
    d, rec = read("new_sources.json")["gates"], read("reconstruction.json")
    rows = []
    for src in FIRST_TWO:
        ratios = rec[src]["ratio_to_fallback"]
        for name, improvement, g in zip(d[src]["channels"], d[src]["I"], d[src]["g"]):
            ratio = f"{ratios[name]:.3f}" if name in ratios else "closed"
            rows.append(
                f"{NEW_NAMES[src]} & {name.replace('_', chr(92) + '_')} & {improvement:.3f} & {g:.2f} & {ratio} \\\\"
            )
        rows.append("\\midrule")
    caption = (
        "New data sources: training-only calibration improvement $I_j$ and gate $g_j$ of every channel, and the "
        "test-context reconstruction error of the deployed repair relative to the deployed fallback with the channel "
        "removed over the whole context (closed channels reproduce the fallback exactly). \\texttt{rv1} is a random "
        "noise column included by the dataset authors."
    )
    head = "\\toprule\nSource & Channel & $I_j$ & $g_j$ & Test ratio \\\\\n\\midrule\n"
    return (
        f"\\begin{{longtable}}{{llrrr}}\n\\caption{{{caption}}}\\label{{tab:s-newsources}}\\\\\n{head}\\endfirsthead\n"
        f"{head}\\endhead\n" + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{longtable}\n"
    )


def newsources_estimators() -> str:
    d, rec = read("new_sources.json")["estimators"], read("reconstruction.json")
    rows = []
    for src in FIRST_TWO:
        for model, model_name in FORECASTERS.items():
            cells = [d[f"{src}|{model}|{b}"] for b in ("contextguard", "ridge_gated", "lw_gated")]
            rows.append(
                f"{NEW_NAMES[src]} & {model_name} & "
                + " & ".join(f"{f2(x['change'])} ({x['wins']}/{x['n']})" for x in cells)
                + " \\\\"
            )
        rel = rec[src]["relative_to_contextguard"]
        rows.append(
            f"{NEW_NAMES[src]} & Reconstruction & -- & {rel['ridge']:.3f}$\\times$ & {rel['lw']:.3f}$\\times$ \\\\"
        )
        rows.append("\\addlinespace")
    caption = (
        "New data sources: gated ContextGuard relative to ungated ContextGuard and to the gated classical estimators. "
        "Forecast rows: geometric MSE change over 10 cells (negative favors gated ContextGuard) and cells won. "
        "Reconstruction rows: error of each gated estimator relative to gated ContextGuard on test contexts with one "
        "channel removed over the whole context."
    )
    header = "Source & Forecaster & vs ungated (\\%) & vs gated ridge (\\%) & vs gated LW (\\%) \\\\"
    return tabular(caption, "tab:s-newsources-est", "llrrr", header, rows[:-1])


def helix_budget() -> str:
    d = read("helix_budget.json")["comparisons"]
    rows = []
    for seed in (2021, 2022, 2023):
        t = d[f"extended_seed{seed}"]
        for loss, loss_name in (("mse", "MSE"), ("mae", "MAE"), ("quantile_loss", "Quantile loss")):
            x = t[loss]
            rows.append(
                f"{seed if loss == 'mse' else ''} & ContextGuard vs extended HELIX & {loss_name} & {f2(x['change'])} & "
                f"{ci(x['ci'])} & {x['wins']}/{x['losses']} \\\\"
            )
        x = t["extended_vs_published_mse"]
        rows.append(
            f" & Extended vs published HELIX & MSE & {f2(x['change'])} & {ci(x['ci'])} & {x['wins']}/{x['losses']} \\\\"
        )
        rows.append("\\addlinespace")
    caption = (
        "HELIX with a ten-times larger training budget (100 epochs, early-stopping patience 10) and three training "
        "seeds, evaluated on the same 160 primary cells as Table~2 of the main text. Negative $\\Delta$ favors the "
        "method named first; intervals are dataset-cluster 95\\% intervals."
    )
    header = "Seed & Comparison & Loss & $\\Delta$ (\\%) & 95\\% CI & $W/L$ \\\\"
    return tabular(caption, "tab:s-helix-budget", "lllrlr", header, rows[:-1])


def depcal() -> str:
    d = read("calibration_equivalence.json")
    names = (
        ("primary", "Primary (Chronos-2, TimesFM 2.5)"),
        ("tirex", "Primary (TiRex)"),
        ("heldout", "Held-out (three forecasters)"),
        ("new_sources", "New data sources (three forecasters)"),
    )
    rows = []
    for key, label in names:
        s = d["sets"][key]
        largest = max(abs(x) for x in s["mse_by_configuration"].values())
        rows.append(
            f"{label} & {s['cells']} & {signed(s['mse'])} & {signed(s['mae'])} & {signed(s['quantile_loss'])} & "
            f"{largest:.2f} \\\\"
        )
    assert d["activation_decisions_identical_in_all_runs"]
    caption = (
        "ContextGuard with the gate calibrated against the deployed fallback (Proposition~3) relative to the published "
        "gate: geometric change (\\%) over all cells of each set, and the largest absolute MSE change of any "
        f"configuration. Activation decisions are identical in all {d['runs']} runs."
    )
    return tabular(caption, "tab:s-depcal", "lrrrrr", "Set & Cells & MSE & MAE & QL & Max config. \\\\", rows)


def rows_penalty() -> str:
    d = read("rows_vs_penalty.json")
    rows = []
    for key, label in LABELS.items():
        r = d[key]
        share = "--" if r["penalty_share"] is None else f"{r['penalty_share']:.2f}"
        rows.append(
            f"{label} & {r['channels']} & {r['fit_missing_percent']:.2f} & {r['ridge_lambda']:g} & {r['rows']:.3f} & "
            f"{r['penalty']:.3f} & {share} \\\\"
        )
        if key in (PRIMARY[-1], HELDOUT[-1]):
            rows.append("\\midrule")
    caption = (
        "Rows versus penalty. Reconstruction error on test contexts with one channel removed over the whole context "
        "(weight one, channels active under ContextGuard's gate, geometric mean over channels). Rows: complete-row "
        "ridge at ContextGuard's penalty $10^{-3}$ relative to ContextGuard (pairwise rows); Penalty: complete-row "
        "ridge at its validated penalty $\\lambda$ relative to $10^{-3}$. Their product is the error of validated "
        "ridge relative to ContextGuard; the share is the penalty's part of its logarithm, reported where validated "
        "ridge trails by at least 5\\%. Missing: share of missing entries in the fit segment."
    )
    header = "Dataset & $C$ & Missing (\\%) & $\\lambda$ & Rows & Penalty & Share \\\\"
    return tabular(caption, "tab:s-rowspenalty", "lrrrrrr", header, rows)


def helix_new() -> str:
    d = read("helix_budget.json")["beyond_primary"]
    rows = []
    trained = [k for k in LABELS if k in d["configurations"]]
    for key in trained:
        e, p = d["configurations"][key]["extended"], d["configurations"][key]["published"]
        rows.append(
            f"{LABELS[key]} & {e['n']} & {f2(e['change'])} & {e['wins']} & {f2(p['change'])} & {p['wins']} \\\\"
        )
        if key == [k for k in trained if k in HELDOUT][-1]:
            rows.append("\\midrule")
    rows.append("\\midrule")
    held = sum(k in HELDOUT for k in trained)
    words = {3: "three"}
    for name, label in (
        ("heldout", f"Held-out ({words[held]} configurations)"),
        ("new_sources", "New sensor networks"),
    ):
        e, p = d["sets"][name]["extended"]["mse"], d["sets"][name]["published"]["mse"]
        rows.append(f"{label} & {e['n']} & {f2(e['change'])} & {e['wins']} & {f2(p['change'])} & {p['wins']} \\\\")
    missing = [LABELS[k] for k in HELDOUT if k in d["heldout_without_training_windows"]]
    caption = (
        "ContextGuard relative to HELIX beyond the primary configurations (Chronos-2 and TimesFM 2.5, both dropout "
        "severities, five fault seeds): geometric MSE change (\\%, negative favors ContextGuard) and cells won, "
        "against HELIX trained with the extended budget (100 epochs, patience 10) and with the published recipe "
        "(seed 2021 for both). HELIX's leakage-free training windows cannot be constructed on the "
        f"{', '.join(missing[:-1])} and {missing[-1]} training prefixes with the settings of "
        "Table~\\ref{tab:s-helix}."
    )
    header = (
        " & & \\multicolumn{2}{c}{Extended HELIX} & \\multicolumn{2}{c}{Published recipe} \\\\\n"
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\nDataset & Cells & MSE (\\%) & Wins & MSE (\\%) & Wins \\\\"
    )
    return tabular(caption, "tab:s-helix-new", "lrrrrr", header, rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build in (
        ("table_newsources", newsources),
        ("table_s_population", population),
        ("table_s_baseline", baseline),
        ("table_s_estimators", estimators),
        ("table_s_healthy", healthy),
        ("table_s_newsources", newsources_channels),
        ("table_s_newsources_est", newsources_estimators),
        ("table_s_helix_budget", helix_budget),
        ("table_s_depcal", depcal),
        ("table_s_rowspenalty", rows_penalty),
        ("table_s_helix_new", helix_new),
    ):
        (OUT / f"{name}.tex").write_text(build())
        print(f"results/tables/{name}.tex")


if __name__ == "__main__":
    main()
