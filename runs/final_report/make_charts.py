"""Code of the two summary charts of the final report (Claude Doc widgets), from scores.csv.

Each chart is a dot plot with two panels (mean IoU and boundary F1 on the test set): one dot
per training run, a tick and a number for the mean of the repeats.

    chart_networks.jsx   rows: the sets of targets; series: U-Net and Res-UNet (AIA 193 alone)
    chart_hmi.jsx        rows: STRIDE set and network; series: AIA 193 alone, AIA 193 + HMI
    chart_summary.jsx    the chart of the short report. rows: the sets of targets, with and without
                         HMI; series: U-Net and Res-UNet

The U-Net runs come from runs/comparison/figures/scores.csv and the Res-UNet runs from
resunet_fixed_scores_all.csv (fixed_scores.py), which has the same columns.

Usage, from the repository root: python runs/final_report/make_charts.py
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
SETS = {
    "union_c0.8": "STRIDE union",
    "spoca_pruned_c0.8": "STRIDE pruned SPoCA",
    "acwe112": "ACWE, 112 images",
    "acwe": "ACWE, all 1551 images",
}
NETWORKS = ["U-Net", "Res-UNet"]
INPUTS = {"AIA 193": "AIA 193 alone", "AIA 193 + HMI": "AIA 193 + HMI magnetogram"}

PANEL = """<g data-claude-anchor='panel-@M@'><text data-claude-text-id='panel-@M@-name' x='X0' y={y0 - 36} fontSize='13' fontWeight='600' fill='var(--cds-text-primary)'>NAME</text>{ticks.map(t => <g key={t}><line x1={px(X0, t)} x2={px(X0, t)} y1={y0 - 26} y2={H - 36} stroke='var(--cds-chart-grid)'/><text x={px(X0, t)} y={H - 18} textAnchor='middle' fill='var(--cds-text-secondary)'>{t.toFixed(1)}</text></g>)}{groups.map(g => series.map(s => { const runs = rows.filter(r => r.row === g && r.series === s); const v = runs.map(r => r.@M@); const y = yOf(g, s); return <g key={`${g}-${s}`}><line x1={px(X0, Math.min(...v))} x2={px(X0, Math.max(...v))} y1={y} y2={y} stroke={colour(s)} strokeWidth='2' strokeOpacity='0.4'/>{runs.map(r => <circle key={r.seed} cx={px(X0, r.@M@)} cy={y} r='4' fill={colour(s)} fillOpacity='0.5' {...datum(r, '@M@')}><title>{`${r.row}, ${r.series}, repeat ${r.seed + 1}: ${r.@M@.toFixed(3)}`}</title></circle>)}<line x1={px(X0, mean(v))} x2={px(X0, mean(v))} y1={y - 8} y2={y + 8} stroke={colour(s)} strokeWidth='3'/><text x={px(X0, Math.max(...v)) + 10} y={y + 4} fill='var(--cds-text-primary)'>{mean(v).toFixed(2)}</text></g>; }))}</g>"""

MODULE = """export default () => <claude.Visualize data-claude-component='SLUG' sources={{rows:{kind:'data', data:[DATA]}}}>{({rows, datum}) => { const uniq = (v, i, a) => a.indexOf(v) === i; const groups = rows.map(r => r.row).filter(uniq), series = rows.map(r => r.series).filter(uniq); const all = rows.flatMap(r => [r.iou, r.f1]); const lo = Math.floor(Math.min(...all) * 10) / 10, hi = Math.ceil(Math.max(...all) * 10) / 10; const ticks = Array.from({length: Math.round((hi - lo) * 10) + 1}, (_, i) => lo + i / 10); const w = 225, y0 = 140, rowH = ROW_HEIGHT, H = HEIGHT; const px = (x0, v) => x0 + (v - lo) / (hi - lo) * w; const colour = s => series.indexOf(s) === 0 ? 'COLOUR0' : 'COLOUR1'; const yOf = (g, s) => y0 + groups.indexOf(g) * rowH + (series.indexOf(s) === 0 ? -10 : 10); const mean = v => v.reduce((a, b) => a + b, 0) / v.length; return <svg viewBox='0 0 760 HEIGHT' role='img' aria-label='TITLE' fontSize='12'><text data-claude-text-id='title' x='16' y='26' fontSize='16' fontWeight='600' fill='var(--cds-text-primary)'>TITLE</text><text data-claude-text-id='note' x='16' y='48' fill='var(--cds-text-secondary)'>NOTE</text><g data-claude-anchor='legend'>{series.map((s, i) => <g key={s}><circle cx={210 + i * LEGEND_STEP} cy='72' r='5' fill={colour(s)}/><text x={220 + i * LEGEND_STEP} y='76' fill='var(--cds-text-primary)'>{s}</text></g>)}</g><g data-claude-anchor='row-names'>{groups.map(g => <text key={g} x='16' y={y0 + groups.indexOf(g) * rowH + 4} fontSize='13' fill='var(--cds-text-primary)'>{g}</text>)}</g>PANELS</svg>; }}</claude.Visualize>;"""


def module(table, slug, title, note, colours, legend_step, row_height=62):
    """The code of one chart. table has the columns row, series, seed, iou and f1."""
    data = ",".join(
        f"{{row:'{r.row}', series:'{r.series}', seed:{r.seed}, iou:{r.iou:.4f}, f1:{r.f1:.4f}}}"
        for r in table.itertuples()
    )
    panels = "".join(
        PANEL.replace("X0", str(x0)).replace("NAME", name).replace("@M@", column)
        for x0, column, name in ((210, "iou", "IoU, mean of the test images"), (500, "f1", "Boundary F1"))
    )
    height = 140 + table.row.nunique() * row_height + 26
    code = MODULE.replace("PANELS", panels).replace("DATA", data).replace("SLUG", slug)
    code = code.replace("ROW_HEIGHT", str(row_height)).replace("HEIGHT", str(height)).replace("LEGEND_STEP", str(legend_step))
    code = code.replace("COLOUR0", colours[0]).replace("COLOUR1", colours[1])
    return code.replace("TITLE", title).replace("NOTE", note)


def main():
    scores = pd.read_csv(HERE.parent / "comparison/figures/scores.csv")
    # The Res-UNet runs are those with the corrected residual blocks (runs/resunet_fixed on the spark).
    fixed = pd.read_csv(HERE / "resunet_fixed_scores_all.csv")
    scores = pd.concat([scores[scores.architecture != "Res-UNet"], fixed])
    scores = scores[scores.inputs.isin(list(INPUTS))].rename(columns={"mean_iou": "iou", "mean_boundary_f1": "f1"})
    note = "One dot per training run, scored on test images. Tick and number: mean of the repeats."

    networks = scores[scores.inputs == "AIA 193"].copy()
    networks["row"] = pd.Categorical(networks.targets.map(SETS), list(SETS.values()))
    networks["series"] = pd.Categorical(networks.architecture, NETWORKS)
    networks = networks.sort_values(["row", "series", "seed"])
    (HERE / "chart_networks.jsx").write_text(
        module(
            networks,
            "scores-by-targets-and-network",
            "TITLE_NETWORKS",
            note,
            ("var(--cds-chart-categorical-1)", "var(--cds-chart-categorical-2)"),
            110,
        )
    )

    stride = scores[scores.targets.isin(["union_c0.8", "spoca_pruned_c0.8"])].copy()
    stride["row"] = stride.targets.map(SETS) + ", " + stride.architecture
    order = [f"{SETS[t]}, {n}" for t in ("union_c0.8", "spoca_pruned_c0.8") for n in NETWORKS]
    stride["row"] = pd.Categorical(stride.row, order)
    stride["series"] = pd.Categorical(stride.inputs.map(INPUTS), list(INPUTS.values()))
    stride = stride.sort_values(["row", "series", "seed"])
    (HERE / "chart_hmi.jsx").write_text(
        module(
            stride,
            "scores-with-and-without-hmi",
            "TITLE_HMI",
            note,
            ("var(--cds-chart-muted)", "var(--cds-chart-categorical-3)"),
            150,
        )
    )
    short = {"union_c0.8": "Union", "spoca_pruned_c0.8": "Pruned SPoCA", "acwe112": "ACWE, 112 images", "acwe": "ACWE, 1551 images"}
    summary = scores.copy()
    summary["row"] = summary.targets.map(short) + summary.inputs.map({"AIA 193": "", "AIA 193 + HMI": " + HMI"})
    order = ["Union", "Union + HMI", "Pruned SPoCA", "Pruned SPoCA + HMI", "ACWE, 112 images", "ACWE, 1551 images"]
    summary["row"] = pd.Categorical(summary.row, order)
    summary["series"] = pd.Categorical(summary.architecture, NETWORKS)
    summary = summary.sort_values(["row", "series", "seed"])
    (HERE / "chart_summary.jsx").write_text(
        module(
            summary,
            "scores-of-all-configurations",
            "TITLE_SUMMARY",
            "One dot per training run, on its test images. Tick and number: mean of the repeats. + HMI: with the magnetogram.",
            ("var(--cds-chart-categorical-1)", "var(--cds-chart-categorical-2)"),
            110,
            row_height=46,
        )
    )
    for name in ("chart_networks.jsx", "chart_hmi.jsx", "chart_summary.jsx"):
        print(name, len((HERE / name).read_text()), "characters")


if __name__ == "__main__":
    main()
