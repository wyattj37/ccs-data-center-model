"""Edit the settings below, then run: python run_experiments.py [--dry-run]."""
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import argparse
import json
import pickle
import matplotlib
import pandas as pd

matplotlib.use('Agg')  # Set the backend before the model imports pyplot.

import ccus_model as model
import network_opt as opt
import candidate_network
import sinks_sources

# USER SETTINGS
# One set of model settings; sweep capture requirements OR 45Q credit levels.
NETWORK_METHOD = 'sequential'  # 'single_match', 'delaunay', or 'sequential'
# Set a .pkl path to save a newly built network.
SAVE_NETWORK = None
# Set a saved .pkl path to reuse a network.
PRECOMPUTED_NETWORK = None
SWEEP = 'capture'               # 'capture' or '45q'
CAPTURE_UNITS = 'mtpa'          # 'mtpa', 'gross_fraction', 'capturable_fraction'
VALUES = list(range(0, 210, 5))
# For a 45Q sweep, use e.g. SWEEP='45q'; VALUES = [70, 75, ..., 110, 115] for example
# The swept credit applies to every period; fixed per-period credits below
# remain available for capture sweeps when tax_credit_on=True.
WARM_START = True               # Sequential: reuse each first-stage incumbent
MAKE_IMAGES = True             # Candidate networks and one solution map per period
OUTPUT_ROOT = 'outputs'         # Relative to this file; absolute paths also work
RUN_NAME = 'test_run'         # None creates a timestamped directory

# Capture costs, power assumptions, storage costs, and gas-engine scenarios.
SOURCE_SETTINGS = {
    'price_of_electricity': 60,
    'max_flowrate_per_train': 2.7,
    'gas_engines': False,
    'gas_engines_in_network': False,
    'retrofit_capex': False,
    'eff': 0.95,
    'capacity_factor': 0.95,
    'storage_fraction': 1,
    'genset_to_sc': False,
    'genset_to_cc': False,
    'storage_facility_capex_fixed': 3500000.0,
    'storage_facility_capex_per_km2': 115000,
    'storage_facility_om_per_km2': 7722,
    'offshore_depth': 6900,
    'default_onshore_depth': 7000
}

# Period keys are 1..num_time_periods. rho and rho_by_sau are Mt/year/well.
MODEL_SETTINGS = {
    'num_time_periods': 1,
    'years_per_time': {1: 30},
    'C_tax_g': {1: 85},
    'C_tax_u': {1: 85},
    'retrofit': 1,
    'retrofit_after_period': 1,  # Premium only for new capture built after period 1
    'delta': 0.06,
    'tax_credit_on': False,
    'min_cap_perc': 0,
    'min_cap_mtpa': 0,
    'lifetime_req': False,  # Year-weighted lifetime target; False: floor each period
    'sau_capacity_pctl': 'p50',
    'dedicated_sinks': False,
    'cutset_cuts': False,
    'cutset_top_n': 20,
    'cost_per_km': {10: 437390, 16: 767139, 20: 1009467, 30: 1625102},
    'Q_c_max': {10: 1117000.0, 16: 3803000.0, 20: 6795000.0, 30: 19477000.0},
    'om_pipe_cost_perc': {10: 0.03, 16: 0.03, 20: 0.03, 30: 0.03},
    'var_pipe_cost_low': 0.5,
    'var_pipe_cost_high': 0.5,
    'well_area_km2': 100,
    'rho': 0.375,
    'rho_by_sau': None,
    'well_cost_per_ft': 1700,
    'well_om_fixed': 180000,
    'well_om_per_ft': 32,
    'var_well_cost': 2,
    'offshore_factor': 10,
    'wells_integer': True
}

# Sequential mode uses 0 pre-prune and 5 post-prune nearest sinks.
NETWORK_SETTINGS = {
    'BBOX': (-106.5, 36.5, -89.9, 25.5),
    'SAU_NAMES': None,
    'SAU_CODES': None,
    'SAU_INDIVIDUAL': [
        'SAU_C50580105', 'SAU_C50450102', 'SAU_C50440101', 'SAU_C50430102',
        'SAU_C50490107', 'SAU_C50470123', 'SAU_C50470121',
    ],
    'INCLUDE_OFFSHORE': False,
    'OFFSHORE_DOMAINS': ['Oligocene-Miocene Detachment', 'North-Central Shelf'],
    'area': 2500,
    'num_regions': None,
    'mw_threshold': 0,
    'single_match_sinks': 20,
    'max_sink_dist_km': None,
    'num_sinks_per_source': 3,
    'post_prune_sinks_per_source': None
}

# Routing, grid junctions, and overlap pruning.
ROUTING_SETTINGS = {
    # Temporary 902 treatment; set delaunay_exclude to () to disable.
    'delaunay_exclude': ('Enchanted Rock El Paso',),
    'delaunay_exclude_sinks': 3,
    'BUFFER': 250,
    'RESCALE': 0.3,
    'junc_spacing': 100000,
    'junc_dist': 50000,
    'prune_overlap': True,
    'prune_long_km': 50,
    'prune_overlap_frac': 0.5,
    'prune_near_cells': 2,
    'source_arc_km': 5.0
}

SOLVER_OPTIONS = {
    'MIPGap': 0.005,
    'TimeLimit': 7200,
    'Presolve': 2,
    'Heuristics': 0.05,
    'Symmetry': 2,
    'MIPFocus': 3,
    'Cuts': 3
}
# Optional first-stage overrides. Ordinary Gurobi options only.
SINGLE_MATCH_SOLVER_OPTIONS = {}
BRANCH_PRIORITY = {}  # e.g. {'s': 10, 'r': 5, 'y': 1}


def validate_settings():
    if NETWORK_METHOD not in ('single_match', 'delaunay', 'sequential'):
        raise ValueError('Unknown NETWORK_METHOD.')
    if SWEEP not in ('capture', '45q'):
        raise ValueError("SWEEP must be 'capture' or '45q'.")
    if CAPTURE_UNITS not in ('mtpa', 'gross_fraction', 'capturable_fraction'):
        raise ValueError('Unknown CAPTURE_UNITS.')
    num_periods = MODEL_SETTINGS['num_time_periods']
    if type(num_periods) is not int or num_periods < 1:
        raise ValueError('num_time_periods must be a positive integer.')
    periods = set(range(1, num_periods + 1))
    for key in ('years_per_time', 'C_tax_g', 'C_tax_u'):
        if set(MODEL_SETTINGS[key]) != periods:
            raise ValueError(f'{key} must contain an entry for each period.')
    if any(type(n) is not int or n <= 0 for n in MODEL_SETTINGS['years_per_time'].values()):
        raise ValueError('years_per_time must contain positive integer year counts.')
    if (type(MODEL_SETTINGS['retrofit_after_period']) is not int or
            not 0 <= MODEL_SETTINGS['retrofit_after_period'] <= num_periods):
        raise ValueError('retrofit_after_period must be an integer from 0 to num_time_periods.')
    if MODEL_SETTINGS['retrofit'] <= 0:
        raise ValueError('retrofit must be positive.')
    if SOURCE_SETTINGS['genset_to_sc'] and SOURCE_SETTINGS['genset_to_cc']:
        raise ValueError('Choose only one gas-engine reclassification.')


def apply_settings():
    for module, settings in ((sinks_sources, SOURCE_SETTINGS), (opt, MODEL_SETTINGS),
                             (model, NETWORK_SETTINGS), (candidate_network, ROUTING_SETTINGS)):
        for name, value in settings.items():
            if not hasattr(module, name):
                raise ValueError(f'Unknown setting {module.__name__}.{name}')
            setattr(module, name, deepcopy(value))
    model.branch_priority = deepcopy(BRANCH_PRIORITY)
    sinks_sources._exclusion_cache.clear()


def apply_run(value, method, network, previous=None):
    opt.direct_mode = method == 'single_match'
    opt.dedicated_sinks = bool(MODEL_SETTINGS['dedicated_sinks']) and opt.direct_mode
    if SWEEP == '45q':
        opt.tax_credit_on = True
        opt.C_tax_g = {t: value for t in opt.years_per_time}
        opt.C_tax_u = dict(opt.C_tax_g)
        opt.min_cap_mtpa = MODEL_SETTINGS['min_cap_mtpa']
        # apply the lower bound from the previous step
        if opt.num_time_periods == 1 and previous is not None:
            p1, X1, Z1, mip = previous
            if value > p1:
                _, af = opt.compute_discount_factors(opt.years_per_time, opt.delta)
                # Convert the NPV gap to Mt/year; relative MIP gaps use |Z1|.
                opt.min_cap_mtpa = max(opt.min_cap_mtpa,
                    X1 - mip * abs(Z1) / (af[1] * (value - p1)))
    else:
        opt.min_cap_mtpa = opt.min_cap_perc = 0
        if CAPTURE_UNITS == 'gross_fraction':
            opt.min_cap_perc = value
        elif CAPTURE_UNITS == 'capturable_fraction':
            opt.min_cap_mtpa = value * sum(s.co2 for s in network[0]) / opt.CO2_SCALE
        else:
            opt.min_cap_mtpa = value
    model.solver_options = {**SOLVER_OPTIONS,
        **(SINGLE_MATCH_SOLVER_OPTIONS if method == 'single_match' else {})}


def run_sweep(values, root):
    apply_settings()
    rows, solutions, union = [], {}, set()

    def solve_stage(method, network, starts=None):
        previous = None
        for index, value in enumerate(values, 1):
            apply_run(value, method, network, previous)
            run_id = f'{SWEEP}_{index:03d}_{value:g}'
            start = (starts or {}).get(value)
            out = root / method / run_id
            print(f'\n[{method} {index}/{len(values)}] {SWEEP}={value:g}')
            summary = model.solve_and_export(network, out, make_images=MAKE_IMAGES, mip_start=start)
            previous = None
            if SWEEP == '45q' and opt.num_time_periods == 1 and summary['mip_gap'] is not None:
                previous = (value, summary['captured_tons_yr'] / opt.CO2_SCALE,
                            summary['objective_MM'], summary['mip_gap'])
            summary.update(network_method=method, run_id=run_id, sweep=SWEEP,
                           sweep_value=value, capture_units=CAPTURE_UNITS if SWEEP == 'capture' else None,
                           tax_credit_on=opt.tax_credit_on, credit_usd_per_t=json.dumps(opt.C_tax_g),
                           lifetime_req=opt.lifetime_req, retrofit=opt.retrofit,
                           retrofit_after_period=opt.retrofit_after_period,
                           precomputed_network=str(PRECOMPUTED_NETWORK) if PRECOMPUTED_NETWORK is not None else None,
                           num_periods=opt.num_time_periods, horizon_years=sum(opt.years_per_time.values()))
            rows.append(summary)
            pd.DataFrame(rows).to_csv(root / 'sweep_summary.csv', index=False)
            if method == 'single_match':
                solution = model.LAST_SOLUTION
                solutions[value] = solution
                if solution is not None:
                    union.update(tuple(sorted((n1, n2)))
                                 for (_, n1, n2, _), opened in solution['y'].items()
                                 if opened > 0.5)
                else:
                    print('No incumbent at this level; it contributes no arcs or warm start.')

    if PRECOMPUTED_NETWORK is not None:
        # The saved object contains candidates and physical/cost data, not a
        # time-indexed model or solution. Build fresh decisions for each target.
        with open(PRECOMPUTED_NETWORK, 'rb') as stream:
            network = pickle.load(stream)
        solve_stage('precomputed', network)
    elif NETWORK_METHOD == 'single_match':
        network = model.build_network('single_match', save_network=SAVE_NETWORK,
            generate_image=MAKE_IMAGES, image_path=root.parent / f'{root.name}_single_match.png')
        solve_stage('single_match', network)
    elif NETWORK_METHOD == 'delaunay':
        network = model.build_network('delaunay', save_network=SAVE_NETWORK,
            generate_image=MAKE_IMAGES, image_path=root.parent / f'{root.name}_delaunay.png')
        solve_stage('delaunay', network)
    else:
        direct = model.build_network('single_match', generate_image=MAKE_IMAGES,
            image_path=root.parent / f'{root.name}_single_match.png')
        solve_stage('single_match', direct)
        network = model.build_network('delaunay', required_arcs=sorted(union),
            sequential=True, save_network=SAVE_NETWORK, generate_image=MAKE_IMAGES,
            image_path=root.parent / f'{root.name}_combined.png')
        spec = dict(union_arcs=sorted(union), pre_prune_sinks_per_source=0,
                    delaunay_exclude=list(candidate_network.delaunay_exclude),
                    delaunay_exclude_sinks=candidate_network.delaunay_exclude_sinks,
                    post_prune_sinks_per_source=5, arc_count=len(network[4]),
                    n_sources=len(network[0]), n_sinks=len(network[1]),
                    contributors=[value for value, solution in solutions.items() if solution is not None])
        (root / 'network_arcs.json').write_text(json.dumps(spec, indent=2) + '\n')
        solve_stage('delaunay', network, starts=solutions if WARM_START else None)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true', help='Validate settings and list solves without routing or solving')
    args = parser.parse_args(argv)
    validate_settings()
    values = VALUES
    stages = (['precomputed'] if PRECOMPUTED_NETWORK is not None else
              ['single_match', 'delaunay'] if NETWORK_METHOD == 'sequential' else [NETWORK_METHOD])
    print(f'{" -> ".join(stages)}: {SWEEP} sweep, {len(values)} levels, {len(stages) * len(values)} solves')
    if PRECOMPUTED_NETWORK is not None:
        print('Precomputed network:', PRECOMPUTED_NETWORK)
        print('Skipping network construction and first-stage solves; no saved solution warm starts.')
    print('Values:', values)
    print('Capture units:', CAPTURE_UNITS if SWEEP == 'capture' else '$/tonne credit')
    print('Years per period:', MODEL_SETTINGS['years_per_time'])
    print('Capture requirement:', 'lifetime (year-weighted)' if MODEL_SETTINGS['lifetime_req'] else 'every period')
    print(f"Retrofit CAPEX multiplier: {MODEL_SETTINGS['retrofit']:g} after period {MODEL_SETTINGS['retrofit_after_period']}")
    if args.dry_run:
        return
    base = Path(__file__).resolve().parent
    output = Path(OUTPUT_ROOT)
    if not output.is_absolute():
        output = base / output
    root = output / (RUN_NAME or datetime.now().strftime('%Y%m%d_%H%M%S'))
    root.mkdir(parents=True, exist_ok=False)
    run_sweep(values, root)
    print(f'\nResults: {root}')

if __name__ == '__main__':
    main()
