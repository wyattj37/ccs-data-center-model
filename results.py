"""Result tables, PDF report, and the main solution map."""
import numpy as np
import pandas as pd
import pyomo.environ as pe
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from xml.sax.saxutils import escape
from reportlab.lib.enums import TA_CENTER

from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle, Paragraph,
    Spacer, PageBreak, KeepTogether
)

# The result post-processing reads the live 45Q toggle (tax_credit_on) from the
# model definition; the discount factors themselves come off the solved model
# (model.df / model.af), so no discount-rate constant is needed here.
import network_opt as _network_opt
# Map-drawing helpers shared with the candidate-network plots.
from candidate_network import plot_cost_map, draw_saus

# 1. MODEL -> DATAFRAMES
def output_results(model, results, sources, sinks, junctions, arcs):
    """Build source, sink, pipeline, and SAU tables in Mt and $MM.

    Levelized cost is NPV cost divided by discounted CO2 ($/tonne)."""


    def round_df(df):
        return df.map(lambda value: round(value, 3)
                      if isinstance(value, (int, float)) and not isinstance(value, bool)
                      else value)

    # Active component lists  (keyed by time period integer)
    active_sources   = {}
    active_sinks     = {}
    active_pipelines = {}

    for t in model.T:
        active_sources[t]   = [i for i in model.S if pe.value(model.s[i, t]) > 0.5]
        active_sinks[t]     = [j for j in model.J if pe.value(model.r[j, t]) > 0.5]
        active_pipelines[t] = [
            (k, c)
            for k in model.K
            for c in model.C
            if pe.value(model.y[c, k, t]) > 0.5
        ]

    source_rows = []
    for t in model.T:
        df      = pe.value(model.df[t])
        af      = pe.value(model.af[t])
        n_t_val = pe.value(model.n_t[t])
        for i in active_sources[t]:
            capex_raw     = pe.value(model.B_s[i, t] * model.alpha[i, t])  # lump-sum $
            fixed_om_yr   = pe.value(model.F_s[i, t] * model.s[i, t])      # $/yr
            var_cost_yr   = pe.value(model.V_s[i, t] * model.a[i, t])      # $/yr
            capex         = capex_raw   * df
            fixed_om      = fixed_om_yr * af
            variable_cost = var_cost_yr * af
            total_cost    = capex + fixed_om + variable_cost
            co2_captured  = pe.value(model.a[i, t])          # Mt/yr
            # Discount CO2 with the same annuity factor as recurring costs.
            co2_captured_disc = co2_captured * af
            levelized_cost = total_cost / co2_captured_disc if co2_captured_disc > 0 else 0.0

            source_rows.append({
                "time_period"       : t,
                "period_years"      : n_t_val,
                "name"              : i,
                "co2_captured_tpy"  : co2_captured,
                "co2_captured_disc" : co2_captured_disc,  # NPV tonnes (levelized denom)
                "capex_npv"         : capex,
                "fixed_om_npv"      : fixed_om,
                "variable_cost_npv" : variable_cost,
                "total_cost_npv"    : total_cost,
                "levelized_cost"    : levelized_cost,
            })

    sources_df = pd.DataFrame(source_rows, columns=[
        "time_period", "period_years", "name",
        "co2_captured_tpy", "co2_captured_disc",
        "capex_npv", "fixed_om_npv", "variable_cost_npv", "total_cost_npv",
        "levelized_cost",
    ])

    sink_to_sau = {}
    for s in sinks:
        if getattr(s, "util", False):
            sink_to_sau[s.name] = None
        else:
            sink_to_sau[s.name] = getattr(s, "sau", None)

    # Pre-compute SAU cumulative CO2 usage through the end of each time period
    sau_cumulative_by_t = {r: {} for r in model.R}
    running_sau_total   = {r: 0.0 for r in model.R}
    for t in sorted(model.T):
        for j in model.J_stor:
            sau_name = sink_to_sau[j]
            if sau_name is not None and sau_name in running_sau_total:
                running_sau_total[sau_name] += pe.value(model.b[j, t]) * pe.value(model.n_t[t])
        for r in model.R:
            sau_cumulative_by_t[r][t] = running_sau_total[r]

    cumulative_co2 = {j: 0.0 for j in model.J}

    sink_rows = []
    tax_credit_mult = 1 if _network_opt.tax_credit_on else 0   # read live value, not import-time snapshot
    for t in sorted(model.T):
        df      = pe.value(model.df[t])
        af      = pe.value(model.af[t])
        n_t_val = pe.value(model.n_t[t])
        for j in model.J:
            stored    = pe.value(model.b[j, t])
            total_co2 = stored * n_t_val
            # Discounted storage in Mt, for levelized cost.
            disc_co2  = stored * af
            cumulative_co2[j] += total_co2    # accumulate regardless of active status

            if j not in active_sinks[t]:
                continue

            is_util = j in model.U

            # Base sink costs: CAPEX is lump-sum (df), O&M recurs yearly (af).
            # Raw (undiscounted) annual values feed the levelized cost.
            base_capex_raw = pe.value(model.B_j[j, t] * model.beta[j, t])  # lump-sum $
            base_om_yr     = pe.value(model.F_j[j, t] * model.r[j, t])     # $/yr
            base_capex = base_capex_raw * df
            base_om    = base_om_yr     * af

            if is_util:
                well_capex_raw   = 0.0
                well_om_yr       = 0.0
                var_cost_yr      = pe.value(model.V_u[j, t] * model.b[j, t])   # $/yr
                num_wells        = None
                num_wells_built  = None
                tax_credit_npv   = tax_credit_mult * pe.value(model.C_tax_u[t] * model.b[j, t]) * af
                util_revenue_npv = pe.value(model.C_util[j, t] * model.b[j, t]) * af
            else:
                well_capex_raw   = pe.value(model.B_w[j, t] * model.omega[j, t])  # lump-sum $
                well_om_yr       = pe.value(model.F_w[j, t] * model.w[j, t])      # $/yr
                var_cost_yr      = pe.value(model.V_w[j, t] * model.b[j, t])      # $/yr
                num_wells        = pe.value(model.w[j, t])
                num_wells_built  = pe.value(model.omega[j, t])
                tax_credit_npv   = tax_credit_mult * pe.value(model.C_tax_g[t] * model.b[j, t]) * af
                util_revenue_npv = 0.0

            well_capex = well_capex_raw * df
            well_om    = well_om_yr     * af
            variable_cost = var_cost_yr * af

            capex      = base_capex + well_capex
            fixed_om   = base_om    + well_om
            total_cost = capex + fixed_om + variable_cost

            levelized_cost = total_cost / disc_co2 if disc_co2 > 0 else 0.0

            total_revenue = tax_credit_npv + util_revenue_npv
            net_npv       = total_revenue - total_cost

            # SAU context for this sink at this period
            sau_name = sink_to_sau[j]
            if sau_name is not None and sau_name in model.R:
                sau_capacity  = pe.value(model.Q_res[sau_name])
                sau_cum_used  = sau_cumulative_by_t[sau_name][t]
                sau_remaining = sau_capacity - sau_cum_used
                sau_pct_used  = (sau_cum_used / sau_capacity) if sau_capacity > 0 else 0.0
            else:
                sau_capacity  = None
                sau_cum_used  = None
                sau_remaining = None
                sau_pct_used  = None

            sink_rows.append({
                "time_period"         : t,
                "period_years"        : n_t_val,
                "name"                : j,
                "is_utilization"      : is_util,
                "co2_stored_tpy"      : stored,
                "co2_stored_total"    : total_co2,        # tCO2/yr × years
                "co2_stored_discounted" : disc_co2,        # NPV tCO2 (diagnostic)
                "cumulative_co2_t"    : cumulative_co2[j],
                "num_wells"           : num_wells,
                "num_wells_built"     : num_wells_built,
                "sau_name"            : sau_name,
                "sau_capacity"        : sau_capacity,
                "sau_cumulative_used" : sau_cum_used,
                "sau_remaining"       : sau_remaining,
                "sau_pct_used"        : sau_pct_used,
                "capex_npv"           : capex,
                "fixed_om_npv"        : fixed_om,
                "variable_cost_npv"   : variable_cost,
                "total_cost_npv"      : total_cost,
                "tax_credit_npv"      : tax_credit_npv,
                "util_revenue_npv"    : util_revenue_npv,
                "total_revenue_npv"   : total_revenue,
                "net_npv"             : net_npv,
                "levelized_cost"      : levelized_cost,
            })

    sinks_df = pd.DataFrame(sink_rows, columns=[
        "time_period", "period_years", "name", "is_utilization",
        "co2_stored_tpy", "co2_stored_total", "co2_stored_discounted", "cumulative_co2_t",
        "num_wells", "num_wells_built",
        "sau_name", "sau_capacity", "sau_cumulative_used", "sau_remaining", "sau_pct_used",
        "capex_npv", "fixed_om_npv", "variable_cost_npv", "total_cost_npv",
        "tax_credit_npv", "util_revenue_npv", "total_revenue_npv", "net_npv",
        "levelized_cost",
    ])

    # SAUs DataFrame — per-SAU capacity utilization rollup
    last_t = sorted(model.T)[-1]
    sau_rows = []
    for r in sorted(model.R):
        capacity  = pe.value(model.Q_res[r])
        sau_sinks = [j for j in model.J_stor if sink_to_sau[j] == r]

        total_used = sum(
            pe.value(model.b[j, t]) * pe.value(model.n_t[t])
            for j in sau_sinks for t in model.T
        )
        wells_final = sum(pe.value(model.w[j, last_t]) for j in sau_sinks)
        active_count = sum(
            1 for j in sau_sinks
            if any(pe.value(model.r[j, t]) > 0.5 for t in model.T)
        )

        remaining = capacity - total_used
        pct_used  = (total_used / capacity) if capacity > 0 else 0.0

        sau_rows.append({
            "sau_name"        : r,
            "capacity_tco2"   : capacity,
            "total_used_tco2" : total_used,
            "remaining_tco2"  : remaining,
            "pct_used"        : pct_used,
            "num_wells_final" : wells_final,
            "active_sinks"    : active_count,
        })

    saus_df = pd.DataFrame(sau_rows, columns=[
        "sau_name", "capacity_tco2", "total_used_tco2", "remaining_tco2",
        "pct_used", "num_wells_final", "active_sinks",
    ])

    pipeline_rows = []
    for t in model.T:
        df      = pe.value(model.df[t])
        af      = pe.value(model.af[t])
        n_t_val = pe.value(model.n_t[t])
        for k, c in active_pipelines[t]:
            abs_flow = pe.value(model.x_plus[k, t])
            if abs_flow < 1e-6:
                continue

            from_node, to_node = (k[0], k[1]) if pe.value(model.x[k, t]) >= 0 else (k[1], k[0])

            const_cost_raw = pe.value(model.B_p[k, c, t] * model.gamma[c, k, t])  # lump-sum $
            om_cost_yr     = pe.value(model.F_p[k, c, t] * model.y[c, k, t])      # $/yr
            var_cost_yr    = pe.value(model.V_p[k, t]) * abs_flow                 # $/yr
            const_cost = const_cost_raw * df
            om_cost    = om_cost_yr     * af
            var_cost   = var_cost_yr    * af
            total_cost = const_cost + om_cost + var_cost

            # $/tCO2: NPV cost over the pipeline's own discounted flow
            flow_disc      = abs_flow * af   # NPV tonnes transported (levelized denom)
            levelized_cost = total_cost / flow_disc if flow_disc > 0 else 0.0

            length     = None
            adj_length = None
            for arc in arcs:
                node1, node2 = arc.nodes
                if (node1.name, node2.name) == k:
                    length     = arc.get_length_meters()
                    adj_length = arc.get_adj_length_meters()

            pipeline_rows.append({
                "time_period"       : t,
                "period_years"      : n_t_val,
                "from_node"         : from_node,
                "to_node"           : to_node,
                "length"            : length,
                "adj_length"        : adj_length,
                "arc"               : f"{from_node} → {to_node}",
                "pipeline_class"    : c,
                "flow_tpy"          : abs_flow,
                "flow_disc"         : flow_disc,         # NPV tonnes (levelized denom)
                "construction_cost" : const_cost,
                "om_cost_npv"       : om_cost,
                "var_cost"          : var_cost,
                "total_cost_npv"    : total_cost,
                "levelized_cost"    : levelized_cost,
            })

    pipelines_df = pd.DataFrame(pipeline_rows, columns=[
        "time_period", "period_years", "from_node", "to_node", "arc", "length", "adj_length",
        "pipeline_class", "flow_tpy", "flow_disc",
        "construction_cost", "om_cost_npv", "var_cost", "total_cost_npv",
        "levelized_cost",
    ])

    # Model is solved in $MM and Mt, so every value pulled off the model above is
    # already in those units. Round all numeric output columns to 3 places.
    sources_df   = round_df(sources_df)
    sinks_df     = round_df(sinks_df)
    pipelines_df = round_df(pipelines_df)
    saus_df      = round_df(saus_df)

    return sources_df, sinks_df, pipelines_df, saus_df, active_sources, active_sinks, active_pipelines

# CSV AND PDF REPORT FORMATTING
# colour palette
DARK      = colors.HexColor("#1a1a2e")
MID       = colors.HexColor("#16213e")
ACCENT    = colors.HexColor("#0f3460")
LIGHT_ROW = colors.HexColor("#e8eaf6")
WHITE     = colors.white

# shared table style factory
def _base_style(header_bg=ACCENT):
    return TableStyle([
        # header row
        ("BACKGROUND",   (0, 0), (-1, 0),  header_bg),
        ("TEXTCOLOR",    (0, 0), (-1, 0),  WHITE),
        ("FONTNAME",     (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, 0),  8),
        ("BOTTOMPADDING",(0, 0), (-1, 0),  5),
        ("LEFTPADDING", (0, 0), (-1, 0), 2),
        ("RIGHTPADDING", (0, 0), (-1, 0), 2),
        ("TOPPADDING",   (0, 0), (-1, 0),  5),
        # body rows
        ("FONTNAME",     (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",     (0, 1), (-1, -1), 7.5),
        ("TOPPADDING",   (0, 1), (-1, -1), 3),
        ("BOTTOMPADDING",(0, 1), (-1, -1), 3),
        ("ROWBACKGROUNDS",(0,1), (-1, -1), [WHITE, LIGHT_ROW]),
        # grid
        ("GRID",         (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
        ("LINEBELOW",    (0, 0), (-1, 0),  1.0, DARK),
        # alignment
        ("ALIGN",        (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
    ])


def _fmt(val):
    """Format model quantities to three decimals."""
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, float):
        return f"{val:,.3f}"
    if isinstance(val, int):
        return f"{val:,}"
    return str(val)


def _section_title(text, styles):
    return Paragraph(
        f"<b>{text}</b>",
        ParagraphStyle(
            "SectionTitle",
            parent=styles["Heading2"],
            textColor=DARK,
            spaceAfter=4,
            spaceBefore=10,
        ),
    )


def _name_cell(text):
    """Wrap long facility names inside their report-table columns."""
    return Paragraph(escape(str(text)), ParagraphStyle(
        'NameCell', fontName='Helvetica', fontSize=7.5, leading=9,
        alignment=TA_CENTER, splitLongWords=True))


def _header_cells(headers):
    style = ParagraphStyle('HeaderCell', fontName='Helvetica-Bold',
                           fontSize=7, leading=9, textColor=WHITE,
                           alignment=TA_CENTER, splitLongWords=False)
    return [Paragraph(escape(text).replace('\n', '<br/>'), style) for text in headers]


def export_results(
    sources_df, sinks_df, pipelines_df, saus_df,
    output_dir,
    filename="results_report",
):
    """Write the three result CSVs and the PDF report."""

    # 1. CSVs
    sources_df.to_csv(f"{output_dir}/sources.csv",   index=False)
    sinks_df.to_csv(  f"{output_dir}/sinks.csv",     index=False)
    pipelines_df.to_csv(f"{output_dir}/pipelines.csv", index=False)
    # 2. Arc legend  (number every unique undirected arc)
    seen, arc_legend = set(), {}
    arc_counter = 1
    for _, row in pipelines_df.iterrows():
        pair = (row["from_node"], row["to_node"])
        rev  = (row["to_node"],  row["from_node"])
        if pair not in seen and rev not in seen:
            arc_legend[pair] = arc_counter
            arc_counter += 1
            seen.add(pair)

    def arc_label(from_node, to_node):
        pair = (from_node, to_node)
        rev  = (to_node,   from_node)
        num  = arc_legend.get(pair) or arc_legend.get(rev, "?")
        return f"Arc {num}"

    # 3. Build PDF
    pdf_path = f"{output_dir}/{filename}.pdf"
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=landscape(letter),
        leftMargin=0.6*inch,  rightMargin=0.6*inch,
        topMargin=0.6*inch,   bottomMargin=0.6*inch,
    )
    styles = getSampleStyleSheet()
    story  = []

    # SOURCES TABLE
    story.append(_section_title("Sources", styles))

    src_headers = [
        "Period", "Source",
        "CO2 Captured\n(Mt/yr)",
        "CAPEX\n($MM)",
        "Fixed O&M\n($MM)",
        "Variable Cost\n($MM)",
        "Total Cost\n($MM)",
    ]
    src_rows = [_header_cells(src_headers)]
    for _, row in sources_df.iterrows():
        src_rows.append([
            _fmt(row["time_period"]),
            _name_cell(row["name"]),
            _fmt(row["co2_captured_tpy"]),
            _fmt(row["capex_npv"]),
            _fmt(row["fixed_om_npv"]),
            _fmt(row["variable_cost_npv"]),
            _fmt(row["total_cost_npv"]),
        ])

    col_w = [0.5, 1.5, 1.2, 1.2, 1.2, 1.2, 1.2]
    col_w = [w * inch for w in col_w]
    src_table = Table(src_rows, colWidths=col_w, repeatRows=1)
    src_table.setStyle(_base_style())
    story.append(src_table)
    story.append(PageBreak())

    # SINKS TABLE
    story.append(_section_title("Sinks (Storage & Utilization)", styles))

    def _fmt_opt(val):
        """Like _fmt, but renders None / NaN as an em-dash."""
        if val is None:
            return "—"
        if isinstance(val, float) and pd.isna(val):
            return "—"
        return _fmt(val)

    snk_headers = [
        "Period", "Sink", "Util?", "Wells",
        "CO2 Stored\n(Mt/yr)",
        "CO2 Stored\n(Mt total)",
        "Cumulative\nCO2 (Mt)",
        "CAPEX\n($MM)",
        "Fixed O&M\n($MM)",
        "Var Cost\n($MM)",
        "Total Cost\n($MM)",
        "Tax Credit\n($MM)",
        "Util Rev\n($MM)",
        "Total Rev\n($MM)",
        "Net NPV\n($MM)",
    ]
    snk_rows = [_header_cells(snk_headers)]
    for _, row in sinks_df.iterrows():
        snk_rows.append([
            _fmt(row["time_period"]),
            _name_cell(row["name"]),
            "Yes" if row["is_utilization"] else "No",
            _fmt_opt(row.get("num_wells")),
            _fmt(row["co2_stored_tpy"]),
            _fmt(row["co2_stored_total"]),
            _fmt(row["cumulative_co2_t"]),
            _fmt(row["capex_npv"]),
            _fmt(row["fixed_om_npv"]),
            _fmt(row["variable_cost_npv"]),
            _fmt(row["total_cost_npv"]),
            _fmt(row["tax_credit_npv"]),
            _fmt(row["util_revenue_npv"]),
            _fmt(row["total_revenue_npv"]),
            _fmt(row["net_npv"]),
        ])

    snk_col_w = [0.38, 0.95, 0.38, 0.42, 0.72, 0.72, 0.72, 0.65, 0.65, 0.60, 0.72, 0.70, 0.60, 0.70, 0.72]
    snk_col_w = [w * inch for w in snk_col_w]
    snk_table = Table(snk_rows, colWidths=snk_col_w, repeatRows=1)
    snk_table.setStyle(_base_style())
    story.append(snk_table)
    story.append(Spacer(1, 0.25 * inch))

    # SAU capacity rollup (shown directly after sinks)
    if not saus_df.empty:
        story.append(_section_title("SAU Capacity Summary", styles))

        sau_headers = [
            "SAU",
            "Capacity\n(Mt)",
            "Total Used\n(Mt)",
            "Remaining\n(Mt)",
            "% Used",
            "Active\nSinks",
            "Wells\n(final period)",
        ]
        sau_rows_out = [sau_headers]
        for _, row in saus_df.iterrows():
            pct = row["pct_used"] * 100 if row["pct_used"] is not None else 0.0
            sau_rows_out.append([
                _name_cell(row["sau_name"]),
                _fmt(row["capacity_tco2"]),
                _fmt(row["total_used_tco2"]),
                _fmt(row["remaining_tco2"]),
                f"{pct:.1f}%",
                _fmt(row["active_sinks"]),
                _fmt(row["num_wells_final"]),
            ])

        sau_col_w = [1.6, 1.2, 1.2, 1.2, 0.8, 0.9, 1.0]
        sau_col_w = [w * inch for w in sau_col_w]
        sau_table = Table(sau_rows_out, colWidths=sau_col_w, repeatRows=1)
        sau_table.setStyle(_base_style(header_bg=MID))
        story.append(KeepTogether([sau_table]))

    story.append(PageBreak())

    # PIPELINES TABLE
    story.append(_section_title("Pipelines", styles))

    pip_headers = [
        "Period", "Arc",
        "Class",
        "Flow\n(Mt/yr)",
        "Length\n(km)",
        "Adj. Length\n(km)",
        "Construction\n($MM)",
        "O&M\n($MM)",
        "Variable",
        "Total Cost\n($MM)",
    ]
    pip_rows = [_header_cells(pip_headers)]
    for _, row in pipelines_df.iterrows():
        label = arc_label(row["from_node"], row["to_node"])
        length_km     = round(row["length"]     / 1000) if row["length"]     is not None else "—"
        adj_length_km = round(row["adj_length"] / 1000) if row["adj_length"] is not None else "—"
        pip_rows.append([
            _fmt(row["time_period"]),
            label,
            _fmt(row["pipeline_class"]),
            _fmt(row["flow_tpy"]),
            _fmt(length_km) if isinstance(length_km, (int, float)) else length_km,
            _fmt(adj_length_km) if isinstance(adj_length_km, (int, float)) else adj_length_km,
            _fmt(row["construction_cost"]),
            _fmt(row["om_cost_npv"]),
            _fmt(row["var_cost"]),
            _fmt(row["total_cost_npv"]),
        ])

    pip_col_w = [0.5, 0.7, 0.5, 1.0, 0.8, 0.9, 1.1, 0.8, 0.8, 1.1]
    pip_col_w = [w * inch for w in pip_col_w]
    pip_table = Table(pip_rows, colWidths=pip_col_w, repeatRows=1)
    pip_table.setStyle(_base_style())
    story.append(pip_table)
    story.append(Spacer(1, 0.3*inch))

    # ARC LEGEND TABLE  (on same page as pipelines if it fits)
    story.append(_section_title("Arc Legend", styles))

    leg_headers = ["Arc #", "From Node", "To Node"]
    leg_rows    = [leg_headers]
    for (from_node, to_node), num in sorted(arc_legend.items(), key=lambda x: x[1]):
        leg_rows.append([f"Arc {num}", _name_cell(from_node), _name_cell(to_node)])

    leg_col_w = [0.7*inch, 2.5*inch, 2.5*inch]
    leg_table = Table(leg_rows, colWidths=leg_col_w, repeatRows=1)
    leg_table.setStyle(_base_style(header_bg=MID))
    story.append(KeepTogether([leg_table]))

    # SUMMARY TABLES  (one page, four focused tables)
    story.append(PageBreak())
    story.append(_section_title("Summary by Time Period", styles))

    periods = sorted(
        set(sources_df["time_period"].tolist() +
            sinks_df["time_period"].tolist() +
            pipelines_df["time_period"].tolist())
    )

    def _safe_levelized(npv_cost, disc_co2):
        """Σ NPV cost / Σ discounted CO2 → $/tCO2 (levelized), or '—' if zero."""
        return _fmt(npv_cost / disc_co2) if disc_co2 > 0 else "—"

    def _pipeline_km(pip_slice):
        """Total length of distinct undirected pipelines, in km."""
        seen_arcs = set()
        total_m   = 0.0
        for _, row in pip_slice.iterrows():
            pair = (row["from_node"], row["to_node"])
            rev  = (row["to_node"],   row["from_node"])
            if pair not in seen_arcs and rev not in seen_arcs:
                seen_arcs.add(pair)
                if row["length"] is not None:
                    total_m += row["length"]
                seen_arcs.add(pair)
        return round(total_m / 1000) if total_m else 0

    def _totals_style(base_style):
        base_style.add("BACKGROUND", (0, -1), (-1, -1), MID)
        base_style.add("TEXTCOLOR",  (0, -1), (-1, -1), WHITE)
        base_style.add("FONTNAME",   (0, -1), (-1, -1), "Helvetica-Bold")
        base_style.add("LINEABOVE",  (0, -1), (-1, -1), 1.0, WHITE)
        return base_style

    # Pre-compute per-period aggregate values used across tables
    period_data = {}
    for t in periods:
        src_t = sources_df[sources_df["time_period"] == t]
        snk_t = sinks_df[sinks_df["time_period"] == t]
        pip_t = pipelines_df[pipelines_df["time_period"] == t]

        # period_years is the same for every row in that period
        n_t_val = src_t["period_years"].iloc[0] if not src_t.empty else (
                  snk_t["period_years"].iloc[0] if not snk_t.empty else 1.0)

        co2_tpy          = src_t["co2_captured_tpy"].sum()   # captured Mt/yr
        co2_stored_tpy   = snk_t["co2_stored_tpy"].sum()     # stored Mt/yr
        co2_stored_total = snk_t["co2_stored_total"].sum()   # Mt stored over period

        period_data[t] = dict(
            src_t            = src_t,
            snk_t            = snk_t,
            pip_t            = pip_t,
            n_t              = n_t_val,
            co2_tpy          = co2_tpy,
            co2_stored_tpy   = co2_stored_tpy,
            co2_stored_total = co2_stored_total,
            cap_disc_co2     = src_t["co2_captured_disc"].sum(),     # NPV Mt (levelized denom)
            store_disc_co2   = snk_t["co2_stored_discounted"].sum(),
            n_sources        = src_t["name"].nunique(),
            n_sinks          = snk_t["name"].nunique(),
            cap_cost         = src_t["total_cost_npv"].sum(),        # $MM NPV (levelized num)
            store_cost       = snk_t["total_cost_npv"].sum(),
            trans_cost       = pip_t["total_cost_npv"].sum(),
            total_rev        = snk_t["total_revenue_npv"].sum(),
            pip_km           = _pipeline_km(pip_t),
        )

    # helper to build & style a summary sub-table
    def _build_sum_table(rows, col_widths_in):
        tbl = Table(rows, colWidths=[w * inch for w in col_widths_in], repeatRows=1)
        tbl.setStyle(_totals_style(_base_style(header_bg=DARK)))
        return tbl

    # TABLE 1 – CAPTURE SUMMARY
    story.append(_section_title("1. Capture", styles))
    cap_headers = [
        "Period", "Yrs",
        "Sources\nOpen",
        "CO2 Captured\n(Mt/yr)",
        "CO2 Stored\n(Mt total)",
        "Cap. Cost\nNPV ($MM)",
        "Levelized Cost\n($/tCO2)",
    ]
    cap_rows = [cap_headers]
    for t in periods:
        d = period_data[t]
        cap_rows.append([
            _fmt(t),
            _fmt(d["n_t"]),
            _fmt(d["n_sources"]),
            _fmt(d["co2_tpy"]),
            _fmt(d["co2_stored_total"]),
            _fmt(d["cap_cost"]),
            _safe_levelized(d["cap_cost"], d["cap_disc_co2"]),
        ])
    all_co2_stored = sinks_df["co2_stored_total"].sum()
    all_cap_disc   = sources_df["co2_captured_disc"].sum()   # NPV Mt captured (levelized denom)
    all_cap_cost   = sources_df["total_cost_npv"].sum()
    cap_rows.append([
        "Total", "—", "—", "—",
        _fmt(all_co2_stored),
        _fmt(all_cap_cost),
        _safe_levelized(all_cap_cost, all_cap_disc),
    ])
    story.append(_build_sum_table(cap_rows, [0.42, 0.42, 0.6, 0.95, 0.95, 1.1, 1.1]))
    story.append(Spacer(1, 0.2 * inch))

    # TABLE 2 – STORAGE SUMMARY
    story.append(_section_title("2. Storage", styles))
    sto_headers = [
        "Period",
        "Sinks\nActive",
        "CO2 Stored\n(Mt/yr)",
        "CO2 Stored\n(Mt total)",
        "Store Cost\nNPV ($MM)",
        "Levelized Cost\n($/tCO2)",
        "Tax Credit\n($MM)",
        "Util. Rev.\n($MM)",
        "Total Rev.\n($MM)",
        "Net Storage\nNPV ($MM)",
    ]
    sto_rows = [sto_headers]
    for t in periods:
        d          = period_data[t]
        snk_t      = d["snk_t"]
        co2_stored = snk_t["co2_stored_tpy"].sum()
        store_cost = d["store_cost"]
        tax_cred   = snk_t["tax_credit_npv"].sum()
        util_rev   = snk_t["util_revenue_npv"].sum()
        total_rev  = snk_t["total_revenue_npv"].sum()
        net_npv    = total_rev - store_cost
        sto_rows.append([
            _fmt(t),
            _fmt(d["n_sinks"]),
            _fmt(co2_stored),
            _fmt(d["co2_stored_total"]),
            _fmt(store_cost),
            _safe_levelized(d["store_cost"], d["store_disc_co2"]),
            _fmt(tax_cred),
            _fmt(util_rev),
            _fmt(total_rev),
            _fmt(net_npv),
        ])
    all_store_cost = sinks_df["total_cost_npv"].sum()
    all_store_disc = sinks_df["co2_stored_discounted"].sum()   # NPV Mt stored (levelized denom)
    sto_rows.append([
        "Total", "—", "—",
        _fmt(all_co2_stored),
        _fmt(all_store_cost),
        _safe_levelized(all_store_cost, all_store_disc),
        _fmt(sinks_df["tax_credit_npv"].sum()),
        _fmt(sinks_df["util_revenue_npv"].sum()),
        _fmt(sinks_df["total_revenue_npv"].sum()),
        _fmt(sinks_df["total_revenue_npv"].sum() - all_store_cost),
    ])
    story.append(_build_sum_table(sto_rows, [0.42, 0.5, 0.82, 0.82, 0.82, 0.95, 0.82, 0.72, 0.82, 0.82]))
    story.append(Spacer(1, 0.2 * inch))

    # TABLE 3 – TRANSPORTATION SUMMARY
    story.append(_section_title("3. Transportation", styles))
    tra_headers = [
        "Period",
        "Active\nArcs",
        "CO2 Flow\n(Mt/yr)",
        "Pipeline\n(km)",
        "Trans. Cost\nNPV ($MM)",
        "Levelized Cost\n($/tCO2)",
    ]
    tra_rows = [tra_headers]
    for t in periods:
        d     = period_data[t]
        pip_t = d["pip_t"]
        n_arcs   = pip_t[["from_node", "to_node"]].drop_duplicates().shape[0]
        co2_flow = pip_t["flow_tpy"].sum()
        tra_rows.append([
            _fmt(t),
            _fmt(n_arcs),
            _fmt(co2_flow),
            _fmt(d["pip_km"]),
            _fmt(d["trans_cost"]),
            _safe_levelized(d["trans_cost"], d["cap_disc_co2"]),
        ])
    all_trans_cost = pipelines_df["total_cost_npv"].sum()
    all_pip_km     = _pipeline_km(pipelines_df)
    tra_rows.append([
        "Total", "—", "—",
        _fmt(all_pip_km),
        _fmt(all_trans_cost),
        _safe_levelized(all_trans_cost, all_cap_disc),
    ])
    story.append(_build_sum_table(tra_rows, [0.42, 0.55, 0.92, 0.78, 1.1, 1.1]))
    story.append(Spacer(1, 0.2 * inch))

    # TABLE 4 – COMBINED (cost + revenue + profit)
    story.append(_section_title("4. Combined", styles))
    cmb_headers = [
        "Period",
        "CO2 Stored\n(Mt total)",
        "Cap.\nCost ($MM)",
        "Store\nCost ($MM)",
        "Trans.\nCost ($MM)",
        "Total\nCost ($MM)",
        "Levelized Cost\n($/tCO2)",
        "Total\nRev. ($MM)",
        "Net\nProfit ($MM)",
    ]
    cmb_rows = [cmb_headers]
    for t in periods:
        d            = period_data[t]
        total_cost   = d["cap_cost"] + d["store_cost"] + d["trans_cost"]
        net_profit   = d["total_rev"] - total_cost
        cmb_rows.append([
            _fmt(t),
            _fmt(d["co2_stored_total"]),
            _fmt(d["cap_cost"]),
            _fmt(d["store_cost"]),
            _fmt(d["trans_cost"]),
            _fmt(total_cost),
            _safe_levelized(total_cost, d["cap_disc_co2"]),
            _fmt(d["total_rev"]),
            _fmt(net_profit),
        ])
    all_cost = all_cap_cost + all_store_cost + all_trans_cost
    all_rev  = sinks_df["total_revenue_npv"].sum()
    cmb_rows.append([
        "Total",
        _fmt(all_co2_stored),
        _fmt(all_cap_cost),
        _fmt(all_store_cost),
        _fmt(all_trans_cost),
        _fmt(all_cost),
        _safe_levelized(all_cost, all_cap_disc),
        _fmt(all_rev),
        _fmt(all_rev - all_cost),
    ])
    story.append(_build_sum_table(cmb_rows, [0.42, 0.82, 0.72, 0.72, 0.72, 0.78, 1.1, 0.78, 0.78]))

    # build
    doc.build(story)
    print(f"PDF saved → {pdf_path}")
    return pdf_path

# 3. FIGURES

# Source-bubble colour by plant technology (datacenter sources carry these
# plant_type labels). Matched case-insensitively by substring.
SOURCE_TYPE_COLORS = {
    "gas engine":     "#8B0000",   # deep red
    "simple cycle":   "#D7191C",   # moderate red
    "combined cycle": "#F4A6A0",   # light red
}
SOURCE_DEFAULT_COLOR = "orangered"


def _source_color(plant_type):
    """Map a source's plant_type to its bubble colour, defaulting to orangered."""
    pt = (plant_type or "").lower()
    for key, color in SOURCE_TYPE_COLORS.items():
        if key in pt:
            return color
    return SOURCE_DEFAULT_COLOR


def plot_solution_network(arcs, line_widths, sources, sinks, sources_df, sinks_df,
                          time_period, out_path, extent, saus=None):
    """Draw the main solution map for one period."""
    src = sources_df[sources_df['time_period'] == time_period]
    snk = sinks_df[sinks_df['time_period'] == time_period]
    selected_sources = set(src.loc[src['co2_captured_tpy'] > 0, 'name'])
    wells_by_sink = dict(zip(snk['name'], snk['num_wells'].fillna(0)))
    opened_sinks = set(snk.loc[(snk['num_wells'].fillna(0) > 0) | (snk['co2_stored_tpy'] > 0), 'name'])
    ordered_sinks = sorted(opened_sinks, key=lambda name: (-wells_by_sink[name], name))
    sink_numbers = {name: i for i, name in enumerate(ordered_sinks, 1)}
    co2_max = max((s.co2_gross for s in sources), default=1) or 1

    fig, ax = plt.subplots(figsize=(9, 9))
    r1, c1, r2, c2 = extent
    plot_cost_map(ax, extent)
    draw_saus(ax, saus, r1, c1)

    # Pipelines
    for arc, width in zip(arcs, line_widths):
        path = arc.path - np.array([r1, c1])
        ax.plot(path[:, 1], path[:, 0], color='black', linewidth=width, zorder=1)

    # sources (coloured by plant type)
    for s in sources:
        if s.arr_idx is None:
            continue
        x = s.arr_idx[1] - c1
        y = s.arr_idx[0] - r1
        co2 = s.co2_gross
        color = _source_color(s.plant_type)
        if s.name in selected_sources:
            ax.scatter(x, y, s=24 + 176 * co2 / co2_max, color=color,
                       edgecolors="black", linewidths=0.5, zorder=4)
        else:
            ax.scatter(x, y, s=24 + 176 * co2 / co2_max, color=color, alpha=0.27,
                       edgecolors="none", zorder=2)

    # sinks (uniform numbered bubbles)
    for sk in sinks:
        if sk.name not in opened_sinks or sk.arr_idx is None:
            continue
        num = sink_numbers[sk.name]
        x = sk.arr_idx[1] - c1
        y = sk.arr_idx[0] - r1
        ax.scatter(x, y, s=120, color="dodgerblue",
                   edgecolors="black", linewidths=0.5, zorder=4)
        ax.text(x, y, str(num), ha="center", va="center",
                color="white", fontsize=7, fontweight="bold", zorder=5)

    # inset: wells per numbered sink (upper-right)
    if sink_numbers:
        nums         = sorted(sink_numbers.values())
        num_to_nm    = {v: k for k, v in sink_numbers.items()}
        sink_by_name = {sk.name: sk for sk in sinks}
        wells        = [wells_by_sink.get(num_to_nm[n], 0) for n in nums]
        max_wells    = [sink_by_name[num_to_nm[n]].area / _network_opt.well_area_km2
                         for n in nums]
        axin = ax.inset_axes([0.73, 0.73, 0.32, 0.30])
        # Pale bars show well capacity; solid bars show wells built.
        axin.barh(nums, max_wells, color="dodgerblue", alpha=0.25, linewidth=0)
        axin.barh(nums, wells, color="dodgerblue", edgecolor="black", linewidth=0.3)
        axin.invert_yaxis()                       # sink #1 at the top
        axin.set_yticks(nums)
        axin.set_yticklabels([str(n) for n in nums], fontsize=6)
        axin.set_xlabel("Wells", fontsize=7)
        axin.set_ylabel("Sink #", fontsize=7)
        axin.set_title("Wells per sink", fontsize=8, weight="bold")
        axin.tick_params(axis="x", labelsize=6)
        axin.patch.set_alpha(0.9)

    # legend
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="dodgerblue", markersize=9, label="Storage sink (#)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SOURCE_TYPE_COLORS["gas engine"],     markersize=9, label="Gas engine"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SOURCE_TYPE_COLORS["simple cycle"],   markersize=9, label="Simple cycle"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SOURCE_TYPE_COLORS["combined cycle"], markersize=9, label="Combined cycle"),
    ]
    handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor="grey",
                              alpha=0.35, markersize=9, label="Source (not selected)"))
    handles.append(Patch(facecolor="mediumpurple", alpha=0.3, edgecolor="#5b3a91", label="SAU (loaded)"))
    for c in sorted(_network_opt.Q_c_max):
        handles.append(Line2D([0], [0], color="black", linewidth=.05 * c, label=f'{c}" pipeline'))
    ax.legend(handles=handles, loc="lower right", framealpha=0.85, fontsize=8)
    ax.axis("off")
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Solution network saved → {out_path}')
    return extent

