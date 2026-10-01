"""Build a data-center network, solve its MILP, and export results."""
from pathlib import Path
import pickle
import time
import math
import pandas as pd
import pyomo.environ as pe
import pyomo.opt as po
import candidate_network
import network_opt
from config import DATA_DIR
from sinks_sources import read_datacenter_data, datacenter_exclusion_stats, read_sau_data, split_saus_to_sinks
from results import output_results, export_results, plot_solution_network

BBOX = (-106.5, 36.5, -89.9, 25.5)
SAU_NAMES = None
SAU_CODES = None
SAU_INDIVIDUAL = ['SAU_C50580105', 'SAU_C50450102', 'SAU_C50440101', 'SAU_C50430102', 'SAU_C50490107', 'SAU_C50470123', 'SAU_C50470121']
INCLUDE_OFFSHORE = False
OFFSHORE_DOMAINS = ['Oligocene-Miocene Detachment', 'North-Central Shelf']
area = 2500
num_regions = None
mw_threshold = 0
single_match_sinks = 20
max_sink_dist_km = None
num_sinks_per_source = 3
post_prune_sinks_per_source = None
solver_options = {'MIPGap': 0.01, 'TimeLimit': 7200, 'Presolve': 2,
                  'Heuristics': 0.05, 'Symmetry': 2, 'MIPFocus': 3, 'Cuts': 3}
branch_priority = {}
LAST_SOLUTION = None
_START_VARS = ('s', 'r', 'y')


def build_network(method='delaunay', required_arcs=None, sequential=False,
                  save_network=None, generate_image=False, image_path=None):
    """Build once for a sweep, optionally saving the network and its image."""
    if method not in ('single_match', 'delaunay'):
        raise ValueError(f'Unknown network method: {method}')
    sources = read_datacenter_data(mw_threshold=mw_threshold, bbox=BBOX)
    saus, gdf = read_sau_data(DATA_DIR / 'SAUs', DATA_DIR / 'SAU_Table.csv',
        sau_names=SAU_NAMES, sau_codes=SAU_CODES, sau_individual=SAU_INDIVIDUAL,
        bbox=BBOX, include_offshore=INCLUDE_OFFSHORE, offshore_domains=OFFSHORE_DOMAINS)
    sinks = split_saus_to_sinks(saus, gdf, area=area, num_regions=num_regions)
    sinks = candidate_network.prune_nodes_outside_region(sinks)
    if not sources or not sinks:
        raise ValueError('The configured region must contain sources and storage sinks.')
    if method == 'single_match':
        sources, sinks, junctions, arcs, extent = candidate_network.get_single_match_network(
            sources, sinks, saus, num_sinks_per_source=single_match_sinks,
            max_dist_km=max_sink_dist_km)
    else:
        sources, sinks, junctions, arcs, extent = candidate_network.get_candidate_network(
            sources, sinks, saus,
            num_sinks_per_source=0 if sequential else num_sinks_per_source,
            post_prune_sinks_per_source=5 if sequential else post_prune_sinks_per_source,
            required_arcs=required_arcs)
    network = (sources, sinks, saus, junctions, arcs, extent)
    if generate_image:
        candidate_network.plot_candidate_network(network, image_path)
    if save_network:
        with open(save_network, 'wb') as stream:
            pickle.dump(network, stream)
    return network


def _pipeline_km_total(pipelines_df):
    if pipelines_df.empty:
        return 0
    seen_arcs = set()
    total_m   = 0.0
    for _, row in pipelines_df.iterrows():
        pair = (row["from_node"], row["to_node"])
        rev  = (row["to_node"],   row["from_node"])
        if pair not in seen_arcs and rev not in seen_arcs:
            seen_arcs.add(pair)
            length = row["length"]
            if length is not None and not pd.isna(length):
                total_m += length
    return round(total_m / 1000) if total_m else 0


def _summarize_run(sources_df, sinks_df, pipelines_df, sources):
    npv_capture   = sources_df["total_cost_npv"].sum()   if not sources_df.empty   else 0.0
    npv_storage   = sinks_df["total_cost_npv"].sum()     if not sinks_df.empty     else 0.0
    npv_transport = pipelines_df["total_cost_npv"].sum() if not pipelines_df.empty else 0.0
    npv_total     = npv_capture + npv_storage + npv_transport

    # Discounted CO2 denominators for the levelized cost:
    cap_disc   = sources_df["co2_captured_disc"].sum() if not sources_df.empty else 0.0
    store_disc = sinks_df["co2_stored_discounted"].sum() if not sinks_df.empty else 0.0

    def per_t(npv_cost, disc_co2):
        return (npv_cost / disc_co2) if disc_co2 > 0 else None

    # wells drilled = sum wells built across all storage-sink rows (util sinks are NaN);
    # sinks opened = distinct sinks active in any period.
    wells_drilled = float(sinks_df["num_wells_built"].fillna(0).sum()) if not sinks_df.empty else 0.0
    sinks_opened  = int(sinks_df["name"].nunique()) if not sinks_df.empty else 0

    # Weight annual rates by period lengths, including uneven future horizons.
    horizon_years = sum(network_opt.years_per_time.values())
    captured_mtpy = ((sources_df["co2_captured_tpy"] *
                      sources_df["time_period"].map(network_opt.years_per_time)).sum() / horizon_years
                     if not sources_df.empty and horizon_years else 0.0)
    captured_tons  = captured_mtpy * network_opt.CO2_SCALE          # Mt/yr -> tCO2/yr
    emissions_tons = sum(s.co2_gross for s in sources)             # gross tCO2/yr (all sources)
    total_mw       = sum((s.capacity_mw or 0) for s in sources)    # MW (0 for non-power sources)
    # Excluded gas engines still count toward total fleet emissions and capacity.
    dropped = datacenter_exclusion_stats(mw_threshold=mw_threshold, bbox=BBOX)
    emissions_tons += dropped["co2_gross"]
    total_mw       += dropped["capacity_mw"]
    emitted_tons   = emissions_tons - captured_tons                # tCO2/yr still emitted
    emitted_per_mw = (emitted_tons / total_mw) if total_mw > 0 else None

    return {
        "captured_tons_yr":       captured_tons,
        "emitted_tons_yr":        emitted_tons,
        "emitted_tons_yr_per_mw": emitted_per_mw,
        "npv_total_MM":           npv_total,
        "npv_capture_MM":         npv_capture,
        "npv_storage_MM":         npv_storage,
        "npv_transport_MM":       npv_transport,
        "cost_total_per_t":       per_t(npv_total, cap_disc),
        "cost_capture_per_t":     per_t(npv_capture, cap_disc),
        "cost_storage_per_t":     per_t(npv_storage, store_disc),
        "cost_transport_per_t":   per_t(npv_transport, cap_disc),
        # Discounted tonnes captured (NPV Mt), the levelized-cost denominator
        "co2_captured_disc_Mt":   cap_disc,
        "pipeline_km":            _pipeline_km_total(pipelines_df),
        "wells_drilled":          wells_drilled,
        "sinks_opened":           sinks_opened,
    }


def _apply_mip_start(model, solution):
    """Transfer the direct solution, leaving additional network arcs closed."""
    placed = 0
    for name in _START_VARS:
        variables = getattr(model, name)
        for variable in variables.values():
            variable.value = 0
        for key, value in solution[name].items():
            if name == 'y' and key not in variables:
                diameter, n1, n2, period = key
                key = (diameter, n2, n1, period)
            if key in variables:
                variables[key].value = round(value)
            elif value > 0.5:
                raise ValueError(f'Active {name} variable missing from network: {key}')
        placed += len(variables)
    return placed


def solve_and_export(network, output_dir, *, make_images=True, mip_start=None):
    """Solve using standard Gurobi limits and optionally replay a binary incumbent."""
    global LAST_SOLUTION
    LAST_SOLUTION = None  # A failed solve must never reuse another run's incumbent.
    sources, sinks, saus, junctions, arcs, extent = network
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    model = network_opt.define_model(pe.ConcreteModel(), sources, saus, sinks, junctions, arcs)
    n_start = _apply_mip_start(model, mip_start) if mip_start else 0
    solver = po.SolverFactory('gurobi_persistent')
    try:
        solver.set_instance(model)
        solver.options.update(solver_options)
        for name, priority in branch_priority.items():
            component = model.find_component(name)
            if component is None or component.ctype is not pe.Var:
                raise ValueError(f'Unknown variable family for branch priority: {name}')
            for variable in component.values():
                solver.set_var_attr(variable, 'BranchPriority', priority)
        if n_start:
            for name in _START_VARS:
                for variable in getattr(model, name).values():
                    solver.set_var_attr(variable, 'Start', variable.value)
            print(f'MIP start: {n_start:,} binary values (extra variables set to zero).')
        # Inspect SolCount before loading; infeasible/time-limited runs can have no solution.
        results = solver.solve(tee=True, load_solutions=False, save_results=False)
        backend = solver._solver_model
        tc = results.solver.termination_condition
        elapsed = round(time.monotonic() - started, 2)
        summary = dict(area=area, well_area_km2=network_opt.well_area_km2,
                       min_cap_perc=network_opt.min_cap_perc,
                       min_cap_mtpa=network_opt.min_cap_mtpa, output_dir=str(out),
                       solve_time_s=elapsed, mip_start_values=n_start)
        if backend.SolCount == 0:
            summary.update(status=f'{tc}_no_solution', mip_gap=None, objective_MM=None)
            return summary
        solver.load_vars()
        mip_gap = float(backend.MIPGap)
        gap_abs = abs(float(backend.ObjBound) - float(backend.ObjVal))
        for variable in model.component_data_objects(pe.Var):
            if variable.value is None:
                variable.set_value(0.0, skip_validation=True)
        LAST_SOLUTION = {
            name: {idx: pe.value(var) for idx, var in getattr(model, name).items()}
            for name in _START_VARS
        }
        sources_df, sinks_df, pipes_df, saus_df, _, _, active_pipes = output_results(
            model, results, sources, sinks, junctions, arcs)
        export_results(sources_df, sinks_df, pipes_df, saus_df, out)
        if make_images:
            images = out / 'images'
            images.mkdir(exist_ok=True)
            by_pair = {frozenset((a.nodes[0].name, a.nodes[1].name)): a for a in arcs}
            for period in model.T:
                selected, widths = [], []
                for pair, diameter in active_pipes.get(period, []):
                    arc = by_pair[frozenset(pair)]
                    if arc not in selected:
                        selected.append(arc)
                        widths.append(0.05 * diameter)
                plot_solution_network(selected, widths, sources, sinks,
                    sources_df, sinks_df, period, images / f'solution_period_{period}.png',
                    extent=extent, saus=saus)
        summary.update(_summarize_run(sources_df, sinks_df, pipes_df, sources))
        denominator = summary['co2_captured_disc_Mt']
        summary.update(status='ok' if tc == po.TerminationCondition.optimal else str(tc),
                       mip_gap=mip_gap if math.isfinite(mip_gap) else None,
                       mip_gap_per_t=gap_abs / denominator if denominator > 0 else None,
                       objective_MM=float(pe.value(model.obj)))
        return summary
    finally:
        solver.close()
