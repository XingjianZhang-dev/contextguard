#!/usr/bin/env python3
"""LaTeX tables of the third revision, generated from ``results/summaries/third_revision``.

table_s_deployed.tex        Table S26  deployed-fallback reduction of the calibration used (Proposition 3)
table_s_components.tex      Table S27  continuous weight and threshold: contrasts between the four variants
table_s_components_ds.tex   Table S28  continuous weight and threshold by dataset and by channel group
table_s_combinations.tex    Table S29  fixed gate under combinations of failed channels
table_s_covariance.tex      Table S30  numerical diagnostics of the pairwise covariance
"""

from __future__ import annotations

import math

from helpers import ALL_NAMES, HELDOUT, NEW_NAMES, PRIMARY, RESULTS, TAU, read

OUT = RESULTS / "tables"
RESIZE = "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{"
BLOCK_ENDS = (PRIMARY[-1], HELDOUT[-1])
GROUPS = (("primary", "Primary"), ("heldout", "Held-out"), ("new_sources", "New networks"))
SIZES = (("1", "1"), ("2", "2"), ("C/4", "$\\lceil C/4\\rceil$"), ("C/2", "$\\lceil C/2\\rceil$"),
         ("3C/4", "$\\lceil 3C/4\\rceil$"), ("C-1", "$C-1$"))  # fmt: skip


def f2(x: float) -> str:
    return f"{round(x, 2) + 0.0:.2f}".replace("-", "$-$")


def signed(x: float) -> str:
    x = round(x, 2) + 0.0
    return "0.00" if x == 0 else f"{x:+.2f}".replace("-", "$-$")


def ci(c) -> str:
    return f"[{f2(c[0])}, {f2(c[1])}]"


def sci(x: float) -> str:
    """``a x 10^b`` with two significant digits; plain decimals between 0.01 and 1000."""
    if x == 0:
        return "0"
    if 0.01 <= abs(x) < 1000:
        return f"{x:.3g}"
    e = math.floor(math.log10(abs(x)))
    m = x / 10**e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return f"${m:.1f}\\times10^{{{e}}}$"


def tabular(caption: str, label: str, columns: str, header: str, rows: list[str], *, place="H", setup="") -> str:
    return (
        f"\\begin{{table}}[{place}]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\small\n{setup}"
        f"{RESIZE}\\begin{{tabular}}{{{columns}}}\n\\toprule\n{header}\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    )


def deployed() -> str:
    d = read("deployed_guarantee.json")
    rows = []
    for key, name in ALL_NAMES.items():
        c = d["configurations"][key]
        active = [ch for ch in c["per_channel"] if ch and ch["g"] > 0]
        reductions = sorted(ch["deployed_reduction"] for ch in active)
        median = reductions[len(reductions) // 2] if len(reductions) % 2 else sum(reductions[len(reductions) // 2 - 1 :][:2]) / 2
        rows.append(
            f"{name} & {c['channels']} & {c['active']} & {c['max_abs_mu']:.3f} & "
            f"{min(ch['I'] for ch in active):.3f} & {reductions[0]:.3f} & {median:.3f} & "
            f"{max(abs(ch['deployed_reduction'] - ch['I']) for ch in active):.3f} & "
            f"{c['active_with_reduction_at_least_tau']}/{c['active']} \\\\"
        )
        if key in BLOCK_ENDS:
            rows.append("\\midrule")
    s = d["summary"]
    caption = (
        "Deployed-fallback form of the calibration used by ContextGuard (Section~3.4, Proposition~3), on the "
        "calibration rows of every configuration. $I_j$: calibrated improvement over the pooled-mean baseline "
        "(Eq.~4); $D_j$: share of the deployed fallback's squared error removed by the deployed repair "
        "$g_j(\\mu_j\\mathbf{1}+p_j)$; $|D_j-I_j|$: largest difference over active channels, the effect of "
        "the term $S_j$. The identity of Proposition~3 (Eq.~9) holds to a relative error of "
        f"{sci(s['max_identity_error'])} on all {s['channels']} channels, and $D_j\\geq\\tau$ for all "
        f"{s['active']} active channels. Blocks: primary configurations, held-out configurations, new sensor networks."
    )
    header = (
        "Dataset & $C$ & Active & $\\max|\\mu_j|$ & $\\min I_j$ & $\\min D_j$ & Median $D_j$ & "
        "$\\max|D_j-I_j|$ & $D_j\\geq\\tau$ \\\\"
    )
    return tabular(caption, "tab:s-deployed", "lrrrrrrrr", header, rows, setup="\\setlength{\\tabcolsep}{4pt}\n")


def combinations() -> str:
    d = read("failure_combinations.json")
    rows = []
    for g, (group, label) in enumerate(GROUPS):
        by = d["pooled"][group]["by_size"]
        first = True
        for key, shown in SIZES:
            a = by.get(key)
            if not a or not a["active_pairs"]:
                continue
            n = a["active_pairs"]
            rows.append(
                f"{label if first else ''} & {shown} & {n} & {a['test_fixed_beats_fallback']} "
                f"({100 * a['test_fixed_beats_fallback'] / n:.1f}\\%) & {a['test_ratio_fixed']:.3f} & "
                f"{a['test_ratio_specific']:.3f} & {a['test_regret']:.3f} & {a['specific_gate_closed']} \\\\"
            )
            first = False
        if g < len(GROUPS) - 1:
            rows.append("\\midrule")
    caption = (
        "Fixed gate under combinations of failed channels (Section~5.6). For random sets $S$ of failed channels "
        f"({d['sets_per_size']} per size and configuration, all sets when there are fewer; configurations with at "
        "least three channels) and every active channel $j\\in S$, Eq.~(2) is solved for the channels that remain "
        "observed. Fixed: the gate $g_j$ of the method, calibrated with only channel $j$ missing. Set-specific: "
        "Eqs.~(3)--(5) recomputed on the calibration rows for the set $S$. Errors are mean squared reconstruction "
        "errors on the rows of the official test contexts relative to the deployed fallback (geometric mean over "
        "pairs); the ratio of the two is the geometric mean of the pairwise ratios. Closed: pairs in which the "
        "set-specific calibration closes the channel. A size that carries two of these names in a configuration is "
        "counted once, under 1, 2 or $C-1$ when it is one of them; in a two-channel configuration the only possible "
        "failure is the calibrated one."
    )
    header = (
        "Configurations & $|S|$ & Pairs & Beats fallback & Fixed & Set-specific & Fixed/set-specific & Closed \\\\"
    )
    return tabular(caption, "tab:s-combinations", "llrrrrrr", header, rows)


def covariance() -> str:
    d = read("covariance_stability.json")
    rows = []
    for key, name in ALL_NAMES.items():
        c = d["configurations"][key]
        rows.append(
            f"{name} & {c['channels']} & {100 * c['rows_with_missing_share']:.2f} & "
            f"{sci(c['min_eigenvalue_pairwise'])} & {sci(c['min_eigenvalue_stored'])} & "
            f"{c['max_eigenvalue_stored']:.2f} & {sci(c['max_condition_number_leave_one_out'])} & "
            f"{sci(c['max_solve_residual'])} & {sci(c['single_vs_double_max_relative_difference'])} & "
            f"{c['psd_projection']['negative_eigenvalues']} \\\\"
        )
        if key in BLOCK_ENDS:
            rows.append("\\midrule")
    caption = (
        "Numerical diagnostics of the pairwise covariance (Section~3.2). Missing: share of fit-segment rows with "
        "at least one missing entry; $\\lambda_{\\min}$: smallest eigenvalue of the pairwise matrix before and after "
        "the diagonal and $10^{-6}I$ steps; $\\lambda_{\\max}$: largest eigenvalue of the stored matrix; $\\kappa$: "
        "largest condition number of the systems $\\Sigma_{O,O}+\\lambda I$ with one channel missing (it bounds the "
        "condition number for every combination of failed channels); residual: largest relative residual of these "
        "solves; single: largest relative difference of the test-context reconstruction error between single and "
        "double precision; negative: eigenvalues that a projection onto the positive semidefinite cone would clip."
    )
    header = (
        "Dataset & $C$ & Missing (\\%) & $\\lambda_{\\min}$ pairwise & $\\lambda_{\\min}$ stored & "
        "$\\lambda_{\\max}$ & $\\kappa$ & Residual & Single & Negative \\\\"
    )
    return tabular(caption, "tab:s-covariance", "lrrrrrrrrr", header, rows, setup="\\setlength{\\tabcolsep}{4pt}\n")


CONTRAST_LABELS = (
    ("W-U", "Weight only vs ungated"),
    ("T-U", "Threshold only vs ungated"),
    ("G-U", "Gate vs ungated"),
    ("G-W", "Gate vs weight only"),
    ("G-T", "Gate vs threshold only"),
)
SET_LABELS = (("primary", "Primary configurations"), ("new_sources", "New sensor networks"))
COMPLETE = {"primary": 160, "new_sources": 80}  # cells of a complete set; an incomplete set is not tabulated


def complete(d: dict, name: str) -> bool:
    return name in d and d[name]["cells"] == COMPLETE[name]
VARIANT_LABELS = (("U", "Ungated"), ("W", "Weight only"), ("T", "Threshold only"), ("G", "Gate"))
LOSS_KEYS = ("mse", "mae", "quantile_loss")


def effect_cells(e: dict) -> str:
    return " & ".join(f"{signed(e[m]['change'])} {ci(e[m]['ci'])}" for m in LOSS_KEYS)


def components() -> str:
    d = read("gate_variants.json")["sets"]
    rows = []
    for name, label in SET_LABELS:
        if not complete(d, name):
            continue
        s = d[name]
        blocks = [(f"{label}, all {s['cells']} cells", s["pooled"]["contrasts"])]
        if name == "primary":
            blocks += [
                ("Primary configurations, 10\\% dropout", s["by_severity"]["1"]["contrasts"]),
                ("Primary configurations, 50\\% dropout", s["by_severity"]["3"]["contrasts"]),
            ]
        for title, c in blocks:
            rows.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{title}}}}} \\\\")
            for key, text in CONTRAST_LABELS:
                m = c[key]["mse"]
                rows.append(f"{text} & {effect_cells(c[key])} & {m['wins']}/{m['losses']}/{m['ties']} \\\\")
            rows.append("\\addlinespace")
    caption = (
        "Continuous weight and threshold (Section~5.3): geometric change (\\%) with dataset-cluster 95\\% interval "
        "between the four variants of the gate on identical cells (Chronos-2 and TimesFM 2.5); negative values favor "
        "the variant named first; W/L/T: cells won, lost and tied in MSE. Weight only: $g_j=\\widehat a_j$; threshold "
        "only: $g_j=\\mathbb{I}[I_j\\geq\\tau]$; gate: Eq.~(5); ungated: $g_j=1$."
    )
    header = "Contrast & MSE (\\%) & MAE (\\%) & QL (\\%) & W/L/T \\\\"
    return tabular(caption, "tab:s-components", "lrrrr", header, rows[:-1])


def components_by_dataset() -> str:
    d = read("gate_variants.json")["sets"]
    rows = []
    for name, _ in SET_LABELS:
        if not complete(d, name):
            continue
        s = d[name]
        for key in s["datasets"]:
            c, comp = s["by_dataset"][key]["contrasts"], s["components"][key]
            changes = " & ".join(signed(c[k]["mse"]["change"]) for k, _ in CONTRAST_LABELS)
            rows.append(
                f"{ALL_NAMES[key]} & {comp['channels']} & {comp['closed']} & {comp['active_weight_below_0.99']} & "
                f"{changes} \\\\"
            )
        rows.append("\\midrule")
    rec_rows = []
    groups = (
        ("closed", "closed by the threshold"),
        ("active_weight_below_one", "active, $\\widehat a_j<1$"),
        ("active_weight_one", "active, $\\widehat a_j=1$"),
    )
    for name, label in SET_LABELS:
        if not complete(d, name):
            continue
        rec = d[name]["reconstruction"]
        for key, text in groups:
            g = rec[key]
            if not g:
                continue
            ratios = " & ".join(f"{g[v]['geometric_mean_ratio']:.3f}" for v, _ in VARIANT_LABELS)
            rec_rows.append(f"{label}, {text} & {g['U']['channels']} & {ratios} \\\\")
        rec_rows.append("\\addlinespace")
    caption = (
        "Continuous weight and threshold by dataset and by channel group. Top: geometric MSE change (\\%) over the 20 "
        "cells of each configuration (Chronos-2 and TimesFM 2.5, two dropout rates, five fault seeds). Closed: "
        "channels closed by the threshold; $\\widehat a_j<0.99$: active channels whose weight is below 0.99; U: "
        "ungated, W: weight only, T: threshold only, G: gate (Table~\\ref{tab:s-components}). Bottom: mean squared "
        "reconstruction error of each variant on the dropped coordinates of the test contexts relative to the deployed "
        "fallback (geometric mean over the $n$ channels of each group)."
    )
    header = "Dataset & $C$ & Closed & $\\widehat a_j<0.99$ & W vs U & T vs U & G vs U & G vs W & G vs T \\\\"
    top = (
        f"{RESIZE}\\begin{{tabular}}{{lrrrrrrrr}}\n\\toprule\n{header}\n\\midrule\n" + "\n".join(rows[:-1])
        + "\n\\bottomrule\n\\end{tabular}}"
    )
    bottom = (
        f"{RESIZE}\\begin{{tabular}}{{lrrrrr}}\n\\toprule\n"
        "Channels & $n$ & " + " & ".join(t for _, t in VARIANT_LABELS) + " \\\\\n\\midrule\n"
        + "\n".join(rec_rows[:-1])
        + "\n\\bottomrule\n\\end{tabular}}"
    )
    return (
        f"\\begin{{table}}[H]\n\\centering\n\\caption{{{caption}}}\n\\label{{tab:s-components-ds}}\n\\small\n"
        f"{top}\n\n\\vspace{{0.8em}}\n\n{bottom}\n\\end{{table}}\n"
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    builders = [("table_s_deployed", deployed), ("table_s_combinations", combinations), ("table_s_covariance", covariance)]
    if (RESULTS / "summaries" / "third_revision" / "gate_variants.json").exists():
        builders += [
            ("table_s_components", components),
            ("table_s_components_ds", components_by_dataset),
        ]
    for name, build in builders:
        (OUT / f"{name}.tex").write_text(build())
        print(f"results/tables/{name}.tex")


if __name__ == "__main__":
    assert TAU == 0.05 and NEW_NAMES
    main()
