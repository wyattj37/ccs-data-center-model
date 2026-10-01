import itertools
import math
import pyomo.environ as pe
from config import GIS_DATA

# Get global data for GIS stuff
CRS_MAIN, CRS_WKT, TRANSFORM, TRANSFORM_DATA, ARR_SHAPE = GIS_DATA

# Modeling parameters to be set

# CREDIT AND TIME PARAMS
# number of time periods
num_time_periods = 3

# number of years in each time period (may be uneven)
years_per_time = {
    1 : 10,
    2 : 10,
    3 : 10
}

# define the capture credit per time period t
C_tax_g = {
    1 : 85,
    2 : 85,
    3 : 85
}

# define the utilization credit per time period t
C_tax_u = {
    1 : 85,
    2 : 85,
    3 : 85
}

# Retrofit premium for new capture installations after this period.
retrofit = 1.18
retrofit_after_period = 1

# discount rate
delta = 0.06

# Is 45Q tax credit being included?
tax_credit_on = False

# Minimum capture requirement for the system as a percent of all emissions
# E.g. 0.4 -> 40% of all emissions must be captured
min_cap_perc = 0.75

# Minimum capture requirement for the system in Mt/yr (model units, NOT tonnes)
# E.g. 10 -> the whole system must capture at least 10 MtCO2/yr
min_cap_mtpa = 0

# Storage-capacity percentile: p5, p50, or p95.
sau_capacity_pctl = "p50"
_SAU_PCTL_IDX = {"p5": 0, "p50": 1, "p95": 2}

direct_mode = False
dedicated_sinks = False

cutset_cuts = False
cutset_top_n = 20

# the emissions goal is cumulative over the whole lifetime of the project
lifetime_req = True

# ARC PARAMS
# cost of 1 km for size (key)" pipeline
cost_per_km = {
    10 : 437390, # $ / km
    16 : 767139, # $ / km
    20 : 1009467,  # $ / km
    30 : 1625102   # $ / km
}

# % of construction cost per year for size (key)" pipeline
om_pipe_cost_perc = {
    10 : 0.03,
    16 : 0.03,
    20 : 0.03,
    30 : 0.03
}

# variable cost
# energy = deltaP / (Co2 density * number of pumps)
var_pipe_cost_low = 0.50 # $/tCO2, for pipes under 250 km
var_pipe_cost_high = 0.50 # for pipes over 250 km

# max amount of flow through (key)" pipeline
Q_c_max = {
    10 : 1.117 * 10**6,
    16 : 3.803 * 10**6,
    20 : 6.795 * 10**6,
    30 : 19.477 * 10**6
}

# Optional pipeline CAPEX/O&M multipliers by unordered endpoint-name pair.
# Example: {frozenset({'source_name', 'sink_name'}): 0.8}.
arc_cost_mult = {}

# INJECTION PARAMS

# effective well area (km^2)
well_area_km2 = 100

# max well injectivity (Mt/year/well)
rho = 0.375

# Per-SAU well injectivity override: {SAU code: Mt/yr/well}
rho_by_sau = None

# cost of drilling a well, per foot of depth (depth taken from each sink/SAU)
well_cost_per_ft = 1700

# yearly O&M cost of a well: fixed term + per-foot of depth
well_om_fixed = 180000      # $ / yr
well_om_per_ft = 32         # $ / ft / yr

# variable cost of operating well
var_well_cost = 2

# increase offshore drilling and om cost by mutiplicative factor
offshore_factor = 10

# define if wells are to be an integer or continuous variable
wells_integer = False

# UNIT SCALING
# The MILP is solved in $MM (millions of dollars) and Mt (megatonnes of CO2)
# Per-tonne costs/credits ($/tonne) are NOT scaled: $/tonne == $MM/Mt
COST_SCALE = 1e6   # divide a dollar amount by this to get $MM
CO2_SCALE  = 1e6   # divide a tonne amount by this to get Mt


def compute_discount_factors(years_per_time, delta):
    # CAPEX is spent up front, operating cash flows are at the end of the year
    # df[t] — discount factor to the start of period t
    # af[t] — ordinary-annuity sum of the per-year discount factors across n_t years

    v = 1.0 / (1.0 + delta)
    df, af = {}, {}
    years_elapsed = 0
    for t in sorted(years_per_time.keys()):
        n = years_per_time[t]
        df[t] = (1 + delta) ** (-years_elapsed)
        # end-of-year: year k of the period lands at years_elapsed + k + 1
        af[t] = sum(v ** (years_elapsed + k + 1) for k in range(n))
        years_elapsed += n
    return df, af       # return the dict with discount and annuity factors


def define_model(model, sources, saus, sinks, junctions, arcs):
    nodes = sources + sinks + junctions

    # Split sinks: geological storage vs. utilization.
    # Everything is indexed by sink name directly; the SAU relationship
    # is only used for the per-SAU capacity constraint.
    utils = [s for s in sinks if getattr(s, "util", False)]
    storage_sinks = [s for s in sinks if not getattr(s, "util", False)]

    # Define Sets
    N = [node.name for node in nodes]
    model.N = pe.Set(initialize=N)

    # SAUs (geological only — util has no capacity concept)
    R = [sau.name for sau in saus]
    model.R = pe.Set(initialize=R)

    # All sinks (storage + util) — b, r, beta, B_j, F_j
    model.J = pe.Set(initialize=[s.name for s in sinks])

    # Storage-only sinks — wells, area, C_tax_g credit
    model.J_stor = pe.Set(initialize=[s.name for s in storage_sinks])

    # Util sinks — C_tax_u + C_util credits, rate-capped instead of well-based
    U = [u.name for u in utils]
    model.U = pe.Set(initialize=U)

    # SAU -> list of its storage sinks (used only for store_capacity)
    sinks_of_sau = {sau.name: [] for sau in saus}
    for s in storage_sinks:
        sinks_of_sau[s.sau].append(s.name)

    S = [node.name for node in nodes if node.node_type == "source"]
    model.S = pe.Set(initialize=S)

    # build the arc set and the node incident set
    K = []
    out_arcs_i = {}
    in_arcs_i = {}
    for arc in arcs:
        node1, node2 = arc.nodes
        k = (node1.name, node2.name)
        K.append(k)
        out_arcs_i.setdefault(node1.name, []).append(k)
        in_arcs_i.setdefault(node2.name, []).append(k)
    model.K = pe.Set(initialize=K, dimen=2)

    model.T = pe.RangeSet(num_time_periods)
    model.n_t = pe.Param(model.T, initialize=years_per_time)

    df_init, af_init = compute_discount_factors(years_per_time, delta)
    model.df = pe.Param(model.T, initialize=df_init)
    model.af = pe.Param(model.T, initialize=af_init)

    C = sorted(Q_c_max.keys())
    model.C = pe.Set(initialize=C) # pipeline diameter classes

    # Define SOURCE COST Params
    B_s = {}
    F_s = {}
    V_s = {}
    for node in sources:
        for t in model.T:
            investment, om, variable = node.costs
            if t > retrofit_after_period:
                investment *= retrofit
            B_s[node.name, t] = investment / COST_SCALE
            F_s[node.name, t] = om / COST_SCALE
            V_s[node.name, t] = variable                  # $/tonne == $MM/Mt (unchanged)
    model.B_s = pe.Param(model.N, model.T, initialize=B_s, default=0)
    model.F_s = pe.Param(model.N, model.T, initialize=F_s, default=0)
    model.V_s = pe.Param(model.N, model.T, initialize=V_s, default=0)

    # Define SINK COST Params
    B_w = {}
    F_w = {}
    V_w = {}
    for storage_sink in storage_sinks:
        well_cost = well_cost_per_ft * storage_sink.depth / COST_SCALE             # drilling cost scales with depth
        well_om = (well_om_fixed + well_om_per_ft * storage_sink.depth) / COST_SCALE # yearly O&M: fixed + per-foot
        for t in model.T:
            B_w[storage_sink.name, t] = well_cost                       # fixed cost of opening well ($MM)
            F_w[storage_sink.name, t] = well_om                         # operating cost of well ($MM/yr)
            V_w[storage_sink.name, t] = var_well_cost                   # variable cost of using well ($/tonne == $MM/Mt, unchanged)
            if storage_sink.offshore:
                B_w[storage_sink.name, t] *= offshore_factor
                F_w[storage_sink.name, t] *= offshore_factor

    B_j = {}                   # fixed cost of opening sink
    F_j = {}                   # operating cost of running sink
    for sink in sinks:
        for t in model.T:
            # Util.costs is (investment, om, variable); Sink.costs is (investment, om)
            investment = sink.costs[0]
            om         = sink.costs[1]
            B_j[sink.name, t] = investment / COST_SCALE
            F_j[sink.name, t] = om / COST_SCALE

    model.B_j = pe.Param(model.J, model.T, initialize=B_j, default=0)
    model.F_j = pe.Param(model.J, model.T, initialize=F_j, default=0)

    model.B_w = pe.Param(model.J_stor, model.T, initialize=B_w, default=0)
    model.F_w = pe.Param(model.J_stor, model.T, initialize=F_w, default=0)
    model.V_w = pe.Param(model.J_stor, model.T, initialize=V_w, default=0)

    B_p = {}
    F_p = {}
    V_p = {}
    for arc in arcs:
        if arc.get_length_meters() <= 250000:
            var_pipe_cost = var_pipe_cost_low
        else:
            var_pipe_cost = var_pipe_cost_high
        node1, node2 = arc.nodes
        # Unspecified arcs retain their baseline cost.
        arc_mult = arc_cost_mult.get(frozenset((node1.name, node2.name)), 1.0)
        for t in model.T:
            for c in model.C:
                adj_length = arc.get_adj_length_meters()
                B_p[(node1.name, node2.name), c, t] = cost_per_km[c] * adj_length / 1000 / COST_SCALE * arc_mult
                F_p[(node1.name, node2.name), c, t] = B_p[(node1.name, node2.name), c, t] * om_pipe_cost_perc[c] # $MM / yr (B_p already scaled)
            V_p[(node1.name, node2.name), t] = var_pipe_cost # $/tonne

    model.B_p = pe.Param(model.K, model.C, model.T, initialize=B_p)
    model.F_p   = pe.Param(model.K, model.C, model.T, initialize=F_p)
    model.V_p   = pe.Param(model.K, model.T, initialize=V_p)

    # Define PHYSICAL NODE Params
    # Total GROSS emissions across all sources (pre-capture) used as the
    # denominator for the global minimum-capture target.
    Q_src = sum(source.co2_gross for source in sources) / CO2_SCALE

    Q_res = {}
    for sau in saus:
        Q_res[sau.name] = sau.capacity[_SAU_PCTL_IDX[sau_capacity_pctl]] / CO2_SCALE
    model.Q_res = pe.Param(model.R, initialize=Q_res)

    R_src = {}      # capturable co2 (gross * eff) — physical cap on a[i,t] via rate_cap
    R_gross = {}    # gross (pre-capture) emissions — basis for policy targets
    A_res = {}
    R_util = {}
    for source in sources:
        R_src[source.name] = source.co2 / CO2_SCALE
        R_gross[source.name] = source.co2_gross / CO2_SCALE
    for sink in storage_sinks:
        A_res[sink.name] = sink.area # km^2
    for u in utils:
        R_util[u.name] = u.rate / CO2_SCALE

    model.R_src   = pe.Param(model.S, initialize=R_src)
    model.R_gross = pe.Param(model.S, initialize=R_gross)
    model.A_res   = pe.Param(model.J_stor, initialize=A_res)
    model.R_util  = pe.Param(model.U, initialize=R_util, default=0)

    # max capacity for 10", 20", 30" (tonnes/yr -> Mt/yr)
    Q_c_max_scaled = {c: q / CO2_SCALE for c, q in Q_c_max.items()}
    model.Q_c_max = pe.Param(model.C, initialize=Q_c_max_scaled)

    # Define TAX CREDIT Params
    # these are already defined with the input params
    model.C_tax_g = pe.Param(model.T, initialize=C_tax_g)
    model.C_tax_u = pe.Param(model.T, initialize=C_tax_u)

    C_util = {}
    for u in utils:
        if u.util_cost:
            for t in model.T:
                C_util[u.name, t] = u.util_cost
    model.C_util = pe.Param(model.U, model.T, initialize=C_util, default=0)

    # Per-ton variable cost paid by a util node (third element of Util.costs)
    V_u = {}
    for u in utils:
        for t in model.T:
            V_u[u.name, t] = u.costs[2]
    model.V_u = pe.Param(model.U, model.T, initialize=V_u, default=0)

    # do some manual upper/lower bounding for the flow variables
    x_ub = max(Q_c_max_scaled.values())

    # cap the number of wells as the area of the sinks divided by area of each well
    well_cap = {sink.name: sink.area / well_area_km2 for sink in storage_sinks}

    # and do some upper bounding on storage sites
    # b[j,t] cap: storage -> rho*w_max (chained capacity); util -> R_util
    # Per-sink injectivity uses the SAU override where given, else global rho.
    rho_ov = {k.removeprefix('SAU_'): v for k, v in (rho_by_sau or {}).items()}
    rho_sink = {sink.name: rho_ov.get(sink.sau, rho)
                for sink in storage_sinks}
    b_ub = {sink.name: rho_sink[sink.name] * well_cap[sink.name] for sink in storage_sinks}
    for u in utils:
        b_ub[u.name] = R_util[u.name]

    # Define Decision Variables
    # direct mode: all arcs run source -> sink, so flow is one-way (x >= 0)
    x_lb = 0 if direct_mode else -x_ub
    model.x     = pe.Var(model.K, model.T, domain=pe.Reals, bounds=(x_lb, x_ub))
    model.x_plus = pe.Var(model.K, model.T, domain=pe.NonNegativeReals, bounds=(0, x_ub))
    model.y     = pe.Var(model.C, model.K, model.T, domain=pe.Binary)
    # Build increments are determined by the binary operating decisions.
    model.gamma = pe.Var(model.C, model.K, model.T, domain=pe.NonNegativeReals, bounds=(0,1))

    model.s     = pe.Var(model.S, model.T, domain=pe.Binary)
    model.alpha = pe.Var(model.S, model.T, domain=pe.NonNegativeReals, bounds=(0,1))
    model.a     = pe.Var(model.S, model.T, domain=pe.NonNegativeReals)

    model.r    = pe.Var(model.J, model.T, domain=pe.Binary) # is sink j open
    model.beta = pe.Var(model.J, model.T, domain=pe.NonNegativeReals, bounds=(0,1)) # was sink j opened this period
    model.b = pe.Var(model.J, model.T, domain=pe.NonNegativeReals, # amount injected into j
                     bounds=lambda m, j, t: (0, b_ub[j]))

    # define if wells are an integer decision variable or not
    well_domain = pe.NonNegativeIntegers if wells_integer else pe.NonNegativeReals

    # give an upper bound from the well limit defined above
    model.w = pe.Var(model.J_stor, model.T, domain=well_domain,
                     bounds=lambda m, j, t: (0, well_cap[j])) # number of wells at storage sink j
    model.omega = pe.Var(model.J_stor, model.T, domain=well_domain,
                        bounds=lambda m, j, t: (0, well_cap[j])) # number of wells built at storage sink j

    tax_credit_mult = 1 if tax_credit_on else 0
    model.profit = pe.Expression(expr=
        tax_credit_mult * sum((model.C_tax_g[t] * model.b[j, t]) * model.af[t] for t in model.T for j in model.J_stor) +
        tax_credit_mult * sum((model.C_tax_u[t] * model.b[j, t]) * model.af[t] for t in model.T for j in model.U) +
        sum((model.C_util[j, t] * model.b[j, t]) * model.af[t] for t in model.T for j in model.U)
    )

    model.cap_cost = pe.Expression(expr=sum(
        model.B_s[i, t] * model.alpha[i, t] * model.df[t] +
        (model.F_s[i, t] * model.s[i, t] +
        model.V_s[i, t] * model.a[i, t]) * model.af[t]
        for t in model.T for i in model.S
    ))

    model.store_cost = pe.Expression(expr=sum(
        model.B_j[j, t] * model.beta[j, t] * model.df[t] +
        model.F_j[j, t] * model.r[j, t] * model.af[t]
        for t in model.T for j in model.J
    ))

    model.well_cost = pe.Expression(expr=sum(
        model.B_w[j, t] * model.omega[j, t] * model.df[t] +
        (model.F_w[j, t] * model.w[j, t] +
        model.V_w[j, t] * model.b[j, t]) * model.af[t]
        for t in model.T for j in model.J_stor
    ))

    model.util_cost = pe.Expression(expr=sum(
        (model.V_u[j, t] * model.b[j, t]) * model.af[t]
        for t in model.T for j in model.U
    ))

    model.pipeline_cost = pe.Expression(expr=sum(
        sum(model.B_p[k, c, t] * model.gamma[c, k, t] * model.df[t] +
            model.F_p[k, c, t] * model.y[c, k, t] * model.af[t]
            for c in model.C) +
        model.V_p[k, t] * model.x_plus[k, t] * model.af[t]
        for t in model.T for k in model.K
    ))

    model.obj = pe.Objective(
        expr=model.profit - model.cap_cost - model.store_cost - model.well_cost - model.util_cost - model.pipeline_cost,
        sense=pe.maximize
    )

    # Define Constraints
    def pipeline_class_lower(model, k1, k2, t):
        k = (k1, k2)
        return -sum(model.Q_c_max[c] * model.y[c, k, t] for c in model.C) <= model.x[k, t]

    def pipeline_class_upper(model, k1, k2, t):
        k = (k1, k2)
        return sum(model.Q_c_max[c] * model.y[c, k, t] for c in model.C) >= model.x[k, t]

    model.pipe_lower = pe.Constraint(model.K, model.T, rule=pipeline_class_lower)
    model.pipe_upper = pe.Constraint(model.K, model.T, rule=pipeline_class_upper)

    def one_class(model, k1, k2, t):
        k = (k1, k2)
        return sum(model.y[c, k, t] for c in model.C) <= 1
    model.one_class = pe.Constraint(model.K, model.T, rule=one_class)

    # some valid inequalities linking flow from a node to the pipeline
    def flow_forces_pipeline(model, i, t):
        incident = out_arcs_i.get(i, []) + in_arcs_i.get(i, [])
        if not incident:
            return pe.Constraint.Skip
        if i in model.S:
            return model.a[i, t] <= model.R_src[i] * sum(model.y[c, k, t] for c in model.C for k in incident)
        elif i in model.J:
            return model.b[i, t] <= b_ub[i] * sum(model.y[c, k, t] for c in model.C for k in incident)
        else:
            # junction
            return pe.Constraint.Skip

    model.flow_forces_pipeline = pe.Constraint(model.N, model.T, rule=flow_forces_pipeline)

    if direct_mode:
        source_names = set(S)
        sink_names = {s.name for s in sinks}
        bad = [k for k in K if k[0] not in source_names or k[1] not in sink_names]
        if bad:
            raise ValueError(
                f"direct_mode requires every arc to run source -> sink "
                f"(use network_method = 'single_match'); offending arcs: {bad[:5]}")

        # a pipeline may be open only if its source end is open
        def pipe_source_open(model, k1, k2, t):
            return sum(model.y[c, (k1, k2), t] for c in model.C) <= model.s[k1, t]
        model.pipe_source_open = pe.Constraint(model.K, model.T, rule=pipe_source_open)

        if dedicated_sinks:
            # at most ONE pipeline may reach a sink, and only if the sink is open
            def pipe_sink_open(model, j, t):
                return sum(model.y[c, k, t] for c in model.C
                           for k in model.K if k[1] == j) <= model.r[j, t]
            model.pipe_sink_open = pe.Constraint(model.J, model.T, rule=pipe_sink_open)
        else:
            # a pipeline may be open only if its sink end is open
            def pipe_sink_open(model, k1, k2, t):
                return sum(model.y[c, (k1, k2), t] for c in model.C) <= model.r[k2, t]
            model.pipe_sink_open = pe.Constraint(model.K, model.T, rule=pipe_sink_open)

    def rate_cap(model, i, t):
        return model.a[i, t] <= model.R_src[i] * model.s[i, t]
    model.rate_cap = pe.Constraint(model.S, model.T, rule=rate_cap)

    # special constraint for 45Q where a site has to capture at least
    # 75% of its emissions
    if tax_credit_on:
        def tax_cred_75(model, i, t):
                return model.s[i, t] * model.R_gross[i] * 0.75 <=  model.a[i, t]
        model.tax_cred_75 = pe.Constraint(model.S, model.T, rule=tax_cred_75)

    # number of wells at a storage sink is upper bounded by
    # 1) is it open (r), 2) region area
    def well_limit(model, j, t):
        return well_area_km2 * model.w[j, t] <= model.A_res[j] * model.r[j, t]
    model.well_limit = pe.Constraint(model.J_stor, model.T, rule=well_limit)

    # injection rate at a storage sink is bounded by the number of wells
    def rate_store(model, j, t):
        return model.b[j, t] <= rho_sink[j] * model.w[j, t]
    model.rate_store = pe.Constraint(model.J_stor, model.T, rule=rate_store)

    # utilization sinks have no wells — rate is capped by the util rate parameter
    def util_rate_cap(model, j, t):
        return model.b[j, t] <= model.R_util[j] * model.r[j, t]
    model.util_rate_cap = pe.Constraint(model.U, model.T, rule=util_rate_cap)

    # total CO2 stored in a SAU across time must stay within its capacity
    # (util has no SAU-wide capacity — it's rate-bounded per period instead)
    def store_capacity(model, r):
        return sum(model.b[j, t] * model.n_t[t]
                   for t in model.T
                   for j in sinks_of_sau[r]) <= model.Q_res[r]
    model.store_capacity = pe.Constraint(model.R, rule=store_capacity)

    def flow(model, i, t):
        f_out = sum(model.x[k, t] for k in model.K if k[0] == i)
        f_in  = sum(model.x[k, t] for k in model.K if k[1] == i)
        net = f_out - f_in
        if i in model.S:
            return net == model.a[i, t]
        elif i in model.J:
            return net == -model.b[i, t]
        else:
            return net == 0

    model.flow = pe.Constraint(model.N, model.T, rule=flow)

    # absolute value of x constraints
    def x_abs_pos(model, k1, k2, t):
        k = (k1, k2)
        return model.x_plus[k,t] >= model.x[k,t]
    def x_abs_neg(model, k1, k2, t):
        k = (k1, k2)
        return model.x_plus[k,t] >= -model.x[k,t]
    model.x_abs_pos = pe.Constraint(model.K, model.T, rule=x_abs_pos)
    model.x_abs_neg = pe.Constraint(model.K, model.T, rule=x_abs_neg)

    # Nonnegative new builds enforce infrastructure continuity.

    def omega_def_rule(model, j, t):
        prev = 0 if t == model.T.first() else model.w[j, t-1]  # first period, all builds are new
        return model.omega[j, t] == model.w[j, t] - prev
    model.omega_def = pe.Constraint(model.J_stor, model.T, rule=omega_def_rule)

    def alpha_def_rule(model, i, t):
        prev = 0 if t == model.T.first() else model.s[i, t-1]
        return model.alpha[i, t] == model.s[i, t] - prev
    model.alpha_def = pe.Constraint(model.S, model.T, rule=alpha_def_rule)

    def beta_def_rule(model, j, t):
        prev = 0 if t == model.T.first() else model.r[j, t-1]
        return model.beta[j, t] == model.r[j, t] - prev
    model.beta_def = pe.Constraint(model.J, model.T, rule=beta_def_rule)

    # A diameter upgrade pays the new class's full CAPEX.
    def gamma_def_rule(model, c, k1, k2, t):
        k = (k1, k2)
        prev = 0 if t == model.T.first() else model.y[c, k, t-1]
        return model.gamma[c, k, t] >= model.y[c, k, t] - prev
    model.gamma_def = pe.Constraint(model.C, model.K, model.T, rule=gamma_def_rule)

    # Keep pipelines open and allow upgrades, but no diameter downgrades.
    def class_monotone_rule(model, c, k1, k2, t):
        if t == model.T.first():
            return pe.Constraint.Skip
        k = (k1, k2)
        tail = [cc for cc in model.C if cc >= c]
        return (sum(model.y[cc, k, t] for cc in tail) >=
                sum(model.y[cc, k, t-1] for cc in tail))
    model.class_monotone = pe.Constraint(model.C, model.K, model.T,
                                         rule=class_monotone_rule)

    # POLICY CONSTRAINTS
    # Main and most basic constraint: the system must capture X Mtpa, either defined
    # as a percentage of the gross emissions or as a flat number
    if min_cap_perc > 0 or min_cap_mtpa > 0:
        cap_requirement = max(min_cap_perc * Q_src, min_cap_mtpa)   # required RATE (Mt/yr)
        if lifetime_req:
            def global_capture_rule(model):
                return sum(model.a[i, t] * model.n_t[t]
                           for i in model.S for t in model.T) >= cap_requirement * sum(model.n_t[t] for t in model.T)
            model.global_capture = pe.Constraint(rule=global_capture_rule)
        else:
            def global_capture_rule(model, t):
                return sum(model.a[i, t] for i in model.S) >= cap_requirement
            model.global_capture = pe.Constraint(model.T, rule=global_capture_rule)

    # These bounds require a capture floor in every period; they are not valid
    # for lifetime targets that permit capture to be deferred.
    if cutset_cuts and not lifetime_req and (min_cap_perc > 0 or min_cap_mtpa > 0):
        q_max = max(Q_c_max_scaled.values())
        R_all = sum(R_src.values())
        top = [s.name for s in sorted(sources, key=lambda s: s.co2, reverse=True)[:cutset_top_n]]
        # all pairs/triples of the top sources, plus the nested chain
        # {largest}, {two largest}, ... which the pairs/triples don't reach
        cut_sets = {frozenset(c) for m in (2, 3) for c in itertools.combinations(top, m)}
        cut_sets |= {frozenset(top[:m]) for m in range(2, len(top) + 1)}

        cut_arcs, cut_rhs = {}, {}
        for S_cut in cut_sets:
            shortfall = cap_requirement - (R_all - sum(R_src[i] for i in S_cut))
            rhs = math.ceil(shortfall / q_max - 1e-9)
            if rhs < 2:     # rhs <= 1 is already implied by flow_forces_pipeline
                continue
            boundary = [k for k in K if (k[0] in S_cut) != (k[1] in S_cut)]
            n = len(cut_arcs)
            cut_arcs[n], cut_rhs[n] = boundary, rhs

        model.CUT = pe.Set(initialize=sorted(cut_arcs))
        def cutset_rule(model, n, t):
            return sum(model.y[c, k, t] for k in cut_arcs[n] for c in model.C) >= cut_rhs[n]
        model.cutset = pe.Constraint(model.CUT, model.T, rule=cutset_rule)

    return model
