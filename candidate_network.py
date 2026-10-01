import geopandas as gpd
import numpy as np
from collections import Counter
from routing import get_path, get_whole_cost, get_mask, get_land_region, coords_to_rowcol, CRS_MAIN
from scipy.spatial import Delaunay, cKDTree, QhullError
from config import CELL_SIZE_M, TRANSFORM, ARR_SHAPE
import time
from shapely.geometry import MultiPoint, Point
from shapely.ops import voronoi_diagram
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Define these for get_path calls
BUFFER = 250
RESCALE = 0.3

# Generate grid junctions parameters for adding junction nodes to network
junc_spacing = 100000
junc_dist = 50000

# Remove long arcs that overlap another candidate corridor.
prune_overlap    = True
prune_long_km    = 50      # only arcs at least this long are prune-eligible
prune_overlap_frac = 0.5   # prune if >= this fraction of cells are near another arc
prune_near_cells = 2       # "near" = within this many cells (Chebyshev)

# Connect a source to any node within this distance (km).
source_arc_km = 5.0

# Optional source-name substrings held out of triangulation and junction layout.
delaunay_exclude = ()
delaunay_exclude_sinks = 3

class Source:
    node_type = "source"

    def __init__(self, name, coords, co2, costs, co2_gross=None,
                 capacity_mw=None, plant_type=None):
        self.name = name
        self.coords = coords    # coordinates in long/lat
        self.co2 = co2          # capturable co2 (gross * capture efficiency); the network only sees this
        self.co2_gross = co2_gross if co2_gross is not None else co2  # all produced co2

        # Metadata for plotting
        self.capacity_mw = capacity_mw
        self.plant_type = plant_type

        investment, om, variable = costs
        self.costs = costs
        self.investment =  investment         # flat cost
        self.om = om                          # cost per time unit
        self.variable = variable              # cost per ton co2

        self.arr_idx = None


class Sink:
    node_type = "sink"
    util = False

    def __init__(self, name, sau, coords, area, costs, offshore=False, depth=None):
        self.name = name
        self.sau = sau              # sau code name
        self.coords = coords        # coordinates in long/lat
        self.area = area            # area of the land
        self.offshore = offshore
        self.depth = depth          # average well depth (ft), used for well cost

        investment, om = costs
        self.costs = costs
        self.investment = investment         # flat cost
        self.om = om                         # cost per time unit

        self.arr_idx = None


class SAU:

    def __init__(self, name, capacity, geometry, offshore=False, depth=None):
        self.name = name
        self.geometry = geometry
        self.capacity = capacity
        self.offshore = offshore
        self.depth = depth          # average well depth (ft), used for well cost

    # split into n regions by the n-means + voronoi diagram method
    # n_samples_factor is the number of interior sample points per cluster
    def split_by_area(self, n, n_samples_factor=500, random_state=0):
        if n < 1:
            raise ValueError('Each SAU requires at least one region.')
        if n == 1:
            center = self.geometry.centroid
            return [(center.x, center.y)], [self.geometry.area], [self.geometry]
        # Sample random interior points
        minx, miny, maxx, maxy = self.geometry.bounds
        rng = np.random.default_rng(random_state)
        points = []
        n_target = n * n_samples_factor
        while len(points) < n_target:
            batch_size = (n_target - len(points)) * 2
            xs = rng.uniform(minx, maxx, size=batch_size)
            ys = rng.uniform(miny, maxy, size=batch_size)
            for x, y in zip(xs, ys):
                if self.geometry.contains(Point(x, y)):
                    points.append([x, y])
                    if len(points) >= n_target:
                        break
        points = np.array(points)

        # K-means clustering
        km = KMeans(n_clusters=n, random_state=random_state, n_init=10).fit(points)
        centers = km.cluster_centers_

        # Voronoi diagram clipped to the original geometry
        centroid_geom = MultiPoint(centers.tolist())
        voronoi = voronoi_diagram(centroid_geom, envelope=self.geometry)
        regions = [self.geometry.intersection(v) for v in voronoi.geoms if not self.geometry.intersection(v).is_empty]

        centroids = [(r.centroid.x, r.centroid.y) for r in regions]
        areas = [r.area for r in regions]
        return centroids, areas, regions

# Junctions are made either after the network consolidation algorithm (where
# only arr_idx is known) or up-front as grid candidates (where lon/lat coords are
# known and arr_idx is filled in later when an Arc is routed through them)
class Junction:
    node_type = "junction"

    def __init__(self, name, arr_idx=None, coords=None):
        self.name = name
        self.arr_idx = arr_idx
        self.coords = coords    # (lon, lat); needed to route least-cost paths


class Arc:
    def __init__(self, node1, node2, rc0, path, cost, adjusted=False):
        self.cost = cost
        self.nodes = (node1, node2)
        # Store path coordinates relative to the full grid.
        path_adj = np.array(path)
        if not adjusted:
            path_adj[:, 0] += rc0[0]
            path_adj[:, 1] += rc0[1]
        self.path = path_adj

        # also define the node's array index values if not already defined
        if node1.arr_idx is None:
            node1.arr_idx = path_adj[0]
        if node2.arr_idx is None:
            node2.arr_idx = path_adj[-1]


    def get_length_meters(self):
        path_length = 0
        for i in range(len(self.path) - 1):
            path_length += np.sqrt((self.path[i+1, 0] - self.path[i, 0])**2 + (self.path[i+1, 1] - self.path[i, 1])**2)
        return path_length * CELL_SIZE_M

    def get_adj_length_meters(self):
        return self.cost * CELL_SIZE_M

# helper: report progress at 20/40/60/80/100% checkpoints
def _report_progress(done, total, label):
    if total == 0:
        return
    for pct in (0.2, 0.4, 0.6, 0.8):
        if done == int(total * pct):
            print(f"    {label}: {int(pct * 100)}% done ({done}/{total})")
            return
    if done == total:
        print(f"    {label}: done ({done}/{total})")

# helper: run a least-cost path between two nodes and append the resulting Arc
def _add_arc(prelim_arcs, n1, n2):
    path, cost, rc0 = get_path(n1.coords, n2.coords, BUFFER, RESCALE)
    prelim_arcs.append(Arc(n1, n2, rc0, path, cost))

# Boolean test of whether each (lon, lat) falls INSIDE the region-of-interest
# Pass in a precomputed mask to avoid re-reading the rasters on repeated calls
def _inside_region(coords_list, mask=None):
    if mask is None:
        mask = get_mask()
    nrows, ncols = mask.shape
    inside = np.zeros(len(coords_list), dtype=bool)
    for i, (lon, lat) in enumerate(coords_list):
        r, c = coords_to_rowcol(lon, lat)
        if 0 <= r < nrows and 0 <= c < ncols:
            inside[i] = not mask[r, c]
    return inside

# Drop any nodes (sinks, typically) whose location falls outside the region-of
# interest outline — the blank/nodata background of the cost map. Returns the
# kept nodes; the input list is not mutated.
def prune_nodes_outside_region(nodes):
    if not nodes:
        return nodes
    inside = _inside_region([n.coords for n in nodes])
    kept = [n for n, ok in zip(nodes, inside) if ok]
    dropped = len(nodes) - len(kept)
    if dropped:
        print(f"  Removed {dropped} node(s) outside region of interest "
              f"({len(kept)} kept)")
    return kept


def generate_grid_junctions(sources, sinks, spacing, min_dist):
    nodes = sources + sinks
    if not nodes:
        return []

    # project existing node coords (lon/lat) -> CRS_MAIN (meters)
    proj = gpd.GeoSeries([Point(*n.coords) for n in nodes],
                         crs="EPSG:4326").to_crs(CRS_MAIN)
    xy = np.array([(p.x, p.y) for p in proj.geometry])

    # convex hull of the source/sink set, in projected (meters) space
    hull = MultiPoint([Point(x, y) for x, y in xy]).convex_hull

    # build the triangular lattice over the hull's bounding box
    minx, miny, maxx, maxy = hull.bounds
    dy = spacing * np.sqrt(3) / 2.0
    candidates = []
    row = 0
    y = miny
    while y <= maxy:
        x = minx + (spacing / 2.0 if row % 2 else 0.0)
        while x <= maxx:
            candidates.append((x, y))
            x += spacing
        y += dy
        row += 1
    candidates = np.array(candidates)
    if len(candidates) == 0:
        return []

    # prune 1: keep only points inside the convex hull
    inside = np.array([hull.contains(Point(x, y)) for x, y in candidates])
    candidates = candidates[inside]
    if len(candidates) == 0:
        return []

    # prune 2: drop points within min_dist of any existing source/sink
    dists, _ = cKDTree(xy).query(candidates, k=1)
    candidates = candidates[dists >= min_dist]
    if len(candidates) == 0:
        return []

    # project the survivors back to lon/lat for Junction.coords
    back = gpd.GeoSeries([Point(x, y) for x, y in candidates],
                         crs=CRS_MAIN).to_crs("EPSG:4326")
    latlon = [(p.x, p.y) for p in back.geometry]

    # prune 3: drop points that land on the blank/nodata background, i.e.
    # outside the region-of-interest outline drawn on the output map
    inside = _inside_region(latlon)
    latlon = [c for c, ok in zip(latlon, inside) if ok]

    junctions = [Junction(f"Junction {i}", coords=c)
                 for i, c in enumerate(latlon)]
    print(f"  Grid junctions kept: {len(junctions)} "
          f"(spacing={spacing} m, min_dist={min_dist} m)")
    return junctions


def get_delaunay_lcp(nodes, num_sinks_per_source=10, junctions=None, source_arc_km=source_arc_km):
    prelim_arcs = []

    if junctions:
        nodes = nodes + junctions

    # project each node onto the cost-array grid and remember its (row, col)
    if len(nodes) < 2:
        return []
    points = np.array([coords_to_rowcol(*node.coords) for node in nodes])

    # Delaunay over the (row, col) positions → set of node-index pairs (edges)
    edges = set()
    try:
        tri = Delaunay(points)
        for simplex in tri.simplices:
            i, j, k = simplex
            for a, b in ((i, j), (j, k), (i, k)):
                edges.add(frozenset((a, b)))
    except QhullError:
        # collinear / too-few-points cases: fall back to fully connecting
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                edges.add(frozenset((i, j)))

    # Qhull silently drops points that are coincident (two nodes projecting to
    # the same grid cell after downsampling), so connecte any orphan to its nearest other node
    connected = {i for edge in edges for i in edge}
    for i in range(len(nodes)):
        if i in connected:
            continue
        dists = np.sum((points - points[i]).astype(np.float64) ** 2, axis=1)
        dists[i] = np.inf
        j = int(np.argmin(dists))
        edges.add(frozenset((i, j)))

    # Augment with source->nearest-sink edges so the graph is denser
    # For each source, add an edge to its num_sinks_per_source nearest sinks by Euclidean distance on coords
    if num_sinks_per_source > 0:
        source_idx = [i for i, n in enumerate(nodes) if n.node_type == "source"]
        sink_idx = [i for i, n in enumerate(nodes) if n.node_type == "sink"]
        before = len(edges)
        for si in source_idx:
            sx, sy = nodes[si].coords
            nearest = sorted(
                sink_idx,
                key=lambda ki: (nodes[ki].coords[0] - sx) ** 2 + (nodes[ki].coords[1] - sy) ** 2,
            )[:num_sinks_per_source]
            for ki in nearest:
                edges.add(frozenset((si, ki)))
        print(f"  Source->nearest-sink edges added: {len(edges) - before} "
              f"(up to {num_sinks_per_source} per source)")

    # Augment so every source connects to *any* node (source/sink/junction) that
    # lies within source_arc_km of it. Distances are computed in CRS_MAIN meters
    # (coords are lon/lat), so the threshold is a true geographic distance.
    if source_arc_km and source_arc_km > 0:
        proj = gpd.GeoSeries([Point(*n.coords) for n in nodes],
                             crs="EPSG:4326").to_crs(CRS_MAIN)
        xy = np.array([(p.x, p.y) for p in proj.geometry])
        source_idx = [i for i, n in enumerate(nodes) if n.node_type == "source"]
        thresh_sq = (source_arc_km * 1000.0) ** 2
        before = len(edges)
        for si in source_idx:
            d2 = np.sum((xy - xy[si]) ** 2, axis=1)
            for ki in np.where(d2 <= thresh_sq)[0]:
                if ki != si:
                    edges.add(frozenset((si, int(ki))))
        print(f"  Source->within-{source_arc_km}km edges added: {len(edges) - before}")

    print(f"  Delaunay edges (grid positions): {len(edges)}")

    for idx, edge in enumerate(edges, start=1):
        i, j = tuple(edge)
        _add_arc(prelim_arcs, nodes[i], nodes[j])
        _report_progress(idx, len(edges), "delaunay arcs")

    return prelim_arcs


def prune_overlapping_arcs(arcs, nodes, long_km, overlap_frac, near_cells=2, verbose=True):
    """Remove long arcs whose paths overlap other candidate corridors."""
    n = len(arcs)
    lengths_km = [a.get_length_meters() / 1000.0 for a in arcs]

    # One KD-tree over every arc's cells, each point tagged with its arc index, so
    # "near another pipeline" is a radius query filtered to a different, kept arc.
    pts, pt_arc = [], []
    for ai, arc in enumerate(arcs):
        cells = np.asarray(arc.path, dtype=float)
        pts.append(cells)
        pt_arc.append(np.full(len(cells), ai, dtype=int))
    pts = np.vstack(pts)
    pt_arc = np.concatenate(pt_arc)
    tree = cKDTree(pts)

    # Node degree over the arc graph (by object id), for the connectivity guard.
    deg = Counter()
    for a in arcs:
        deg[id(a.nodes[0])] += 1
        deg[id(a.nodes[1])] += 1

    kept = [True] * n
    pruned = 0
    for i in sorted(range(n), key=lambda k: lengths_km[k], reverse=True):
        if lengths_km[i] < long_km:
            break  # sorted descending: nothing left is long enough
        cells_i = np.asarray(arcs[i].path, dtype=float)
        neighbors = tree.query_ball_point(cells_i, r=near_cells, p=np.inf)
        covered = sum(
            any(pt_arc[j] != i and kept[pt_arc[j]] for j in nl)
            for nl in neighbors
        )
        if covered / len(cells_i) < overlap_frac:
            continue
        u, v = id(arcs[i].nodes[0]), id(arcs[i].nodes[1])
        if deg[u] >= 2 and deg[v] >= 2:      # keep every node attached to >=1 arc
            kept[i] = False
            deg[u] -= 1
            deg[v] -= 1
            pruned += 1

    new_arcs = [a for a, k in zip(arcs, kept) if k]
    if verbose:
        print(f"  Prune (long>={long_km}km, overlap>={overlap_frac:.0%}, "
              f"near={near_cells}): {n} -> {len(new_arcs)} arcs ({pruned} pruned)")
    return new_arcs


def _arc_pairs(arcs):
    """Unordered {name, name} pairs the network already carries."""
    return {frozenset((a.nodes[0].name, a.nodes[1].name)) for a in arcs}


def add_nearest_sink_arcs(arcs, sources, sinks, num_sinks_per_source, verbose=True):
    """Add missing arcs to each source's nearest sinks, ranked on the cost grid."""
    if not num_sinks_per_source:
        return arcs

    have = _arc_pairs(arcs)
    sink_rc = np.array([coords_to_rowcol(*s.coords) for s in sinks], dtype=float)

    pairs = []
    for src in sources:
        rc = np.array(coords_to_rowcol(*src.coords), dtype=float)
        d = np.sqrt(((sink_rc - rc) ** 2).sum(axis=1))
        for i in np.argsort(d)[:num_sinks_per_source]:
            snk = sinks[int(i)]
            if frozenset((src.name, snk.name)) not in have:
                pairs.append((src, snk))
                have.add(frozenset((src.name, snk.name)))

    for idx, (src, snk) in enumerate(pairs, start=1):
        _add_arc(arcs, src, snk)
        if verbose:
            _report_progress(idx, len(pairs), "nearest-sink arcs")
    if verbose:
        print(f"  Post-prune source->{num_sinks_per_source}-nearest-sink arcs added: "
              f"{len(pairs)}")
    return arcs


def add_required_arcs(arcs, nodes, required):
    """Add selected single-match arcs after pruning, in either orientation."""
    have = _arc_pairs(arcs)
    by_name = {node.name: node for node in nodes}
    added = 0
    for n1, n2 in required:
        pair = frozenset((n1, n2))
        if pair not in have:
            _add_arc(arcs, by_name[n1], by_name[n2])
            have.add(pair)
            added += 1
    print(f'  Required arcs added: {added} of {len(required)} requested')
    return arcs


def get_candidate_network(sources, sinks, saus, num_sinks_per_source=10,
                          post_prune_sinks_per_source=None, required_arcs=None):
    """Build Delaunay arcs, prune overlaps, then add protected sink connections."""
    t1 = time.time()
    held_out = [s for s in sources
                if any(name in s.name for name in delaunay_exclude)]
    tri_sources = [s for s in sources if s not in held_out]
    if held_out:
        print(f"  Held out of the triangulation: {[s.name for s in held_out]}")
    nodes = tri_sources + sinks

    print("Running Delaunay (grid-position) prelim network.")
    junctions = generate_grid_junctions(tri_sources, sinks, junc_spacing, junc_dist)
    arcs = get_delaunay_lcp(nodes, num_sinks_per_source=num_sinks_per_source, junctions=junctions, source_arc_km=source_arc_km)

    if prune_overlap:
        print("Pruning redundant overlapping arcs.")
        arcs = prune_overlapping_arcs(arcs, sources + sinks + junctions,
                                      prune_long_km, prune_overlap_frac, prune_near_cells)
        connected = {node for arc in arcs for node in arc.nodes}
        junctions = [j for j in junctions if j in connected]

    # These connections and the single-match union must survive overlap pruning.
    if post_prune_sinks_per_source:
        print("Adding post-prune source->nearest-sink arcs.")
        add_nearest_sink_arcs(arcs, tri_sources, sinks, post_prune_sinks_per_source)

    if held_out:
        print("Connecting held-out sources to their nearest sinks.")
        add_nearest_sink_arcs(arcs, held_out, sinks, delaunay_exclude_sinks)

    if required_arcs:
        print("Adding required arcs (harvested from the single-match solutions).")
        add_required_arcs(arcs, sources + sinks + junctions, required_arcs)

    print(f"Candidate network: {len(arcs)} arcs, {len(junctions)} junctions.")
    extent = network_extent(arcs)

    return sources, sinks, junctions, arcs, extent

# Build a single-match (direct source->sink) candidate network: each source
# connects to its num_sinks_per_source nearest sinks (Euclidean distance), optionally capped at max_dist_km
def get_single_match_network(sources, sinks, saus, num_sinks_per_source=15,
                             max_dist_km=None):
    t1 = time.time()
    print("Running single-match (direct source->sink) prelim network.")

    sink_rc = np.array([coords_to_rowcol(*s.coords) for s in sinks], dtype=float)
    max_cells = None if max_dist_km is None else max_dist_km * 1000.0 / CELL_SIZE_M

    pairs = []
    for src in sources:
        rc = np.array(coords_to_rowcol(*src.coords), dtype=float)
        dists = np.sqrt(((sink_rc - rc) ** 2).sum(axis=1))
        nearest = np.argsort(dists)[:num_sinks_per_source]
        kept = [i for i in nearest if max_cells is None or dists[i] <= max_cells]
        if not kept:  # always keep a source's nearest sink
            kept = [int(np.argmin(dists))]
        pairs.extend((src, sinks[int(i)]) for i in kept)

    # drop sinks no source selected
    connected = {id(snk) for _, snk in pairs}
    kept_sinks = [s for s in sinks if id(s) in connected]
    if len(kept_sinks) < len(sinks):
        print(f"  Dropped {len(sinks) - len(kept_sinks)} sink(s) not selected by any source "
              f"({len(kept_sinks)} kept)")
    sinks = kept_sinks

    print(f"  Direct source->sink arcs to route: {len(pairs)} "
          f"(up to {num_sinks_per_source} nearest sinks/source"
          + (f", max {max_dist_km} km" if max_dist_km is not None else "") + ")")

    arcs = []
    for idx, (src, snk) in enumerate(pairs, start=1):
        _add_arc(arcs, src, snk)
        _report_progress(idx, len(pairs), "direct arcs")

    extent = network_extent(arcs)

    return sources, sinks, [], arcs, extent

# plot whatever map is defined in the config
def plot_cost_map(ax, extent):
    r1, c1, r2, c2 = extent
    cost_map = get_whole_cost()[r1:r2, c1:c2].copy()
    cost_map[get_mask()[r1:r2, c1:c2]] = np.nan
    ax.imshow(cost_map, vmax=30, cmap='YlOrBr')


def draw_saus(ax, saus, r1, c1):
    """Draw SAU polygons clipped to the valid region, in cost-grid coordinates."""
    if not saus:
        return

    land = get_land_region()

    def _to_xy(coord_seq):
        xy = np.asarray(coord_seq.coords)
        cols = (xy[:, 0] - TRANSFORM.c) / TRANSFORM.a - c1
        rows = (xy[:, 1] - TRANSFORM.f) / TRANSFORM.e - r1
        return cols, rows

    for sau in saus:
        geom = getattr(sau, "geometry", None)
        if geom is None:
            continue
        clipped = geom.intersection(land)
        if clipped.is_empty:
            continue
        if clipped.geom_type == "Polygon":
            polys = [clipped]
        elif clipped.geom_type in ("MultiPolygon", "GeometryCollection"):
            polys = [g for g in clipped.geoms if g.geom_type == "Polygon" and not g.is_empty]
        else:
            continue
        for poly in polys:
            cols, rows = _to_xy(poly.exterior)
            ax.fill(cols, rows, facecolor="mediumpurple", alpha=0.2,
                    edgecolor="#5b3a91", linewidth=0.8, zorder=0.6)
            for interior in poly.interiors:
                icols, irows = _to_xy(interior)
                ax.plot(icols, irows, color="#5b3a91", linewidth=0.6, zorder=0.7)


def network_extent(arcs):
    """The original candidate-map extent, without generating a figure."""
    if not arcs:
        return (0, 0, *ARR_SHAPE)
    points = np.array([node.arr_idx for arc in arcs for node in arc.nodes])
    low, high = points.min(axis=0), points.max(axis=0)
    pad = np.maximum(((high - low) * 0.25).astype(int), 1)
    low = np.maximum(low - pad, 0).astype(int)
    high = np.minimum(high + pad, ARR_SHAPE).astype(int)
    return (*low, *high)


def plot_candidate_network(network, out_path):
    """Save the full candidate network with all arcs."""

    sources, sinks, saus, junctions, arcs, extent = network
    r1, c1, _, _ = extent
    fig, ax = plt.subplots(figsize=(8, 8))
    plot_cost_map(ax, extent)
    draw_saus(ax, saus, r1, c1)

    offset = np.array([r1, c1])
    for arc in arcs:
        path = arc.path - offset
        ax.plot(path[:, 1], path[:, 0], color='black', linewidth=0.75,
                linestyle='--', zorder=1)

    for nodes, color, size in ((sources, 'orangered', 24),
                               (sinks, 'dodgerblue', 24),
                               (junctions, 'gray', 12)):
        points = [(node.arr_idx[1] - c1, node.arr_idx[0] - r1)
                  for node in nodes if node.arr_idx is not None]
        if points:
            x, y = zip(*points)
            ax.scatter(x, y, s=size, color=color, edgecolors='black',
                       linewidths=0.3, zorder=2)

    ax.axis('off')
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Candidate network saved → {out_path}')
