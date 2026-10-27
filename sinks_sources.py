import numpy as np
import pandas as pd
import geopandas as gpd
from pyproj import Transformer
from candidate_network import Source, Sink, SAU
from load_sau_data import load_sau_data, clip_to_bbox
from config import GIS_DATA, DATA_DIR

CRS_MAIN = GIS_DATA[0]
_to_lonlat = Transformer.from_crs(CRS_MAIN, 'EPSG:4326', always_xy=True)

# Define Cost Functions for CAPTURE
price_of_electricity = 60       # $ / MWh

max_flowrate_per_train = 2.7    # megatonnes per year max for one capture train

# turn this on or off for whether or not the gas engine sites should be capturable
gas_engines = False

# turn this off to not include gas engines in the routing / candidate
# network generation step
gas_engines_in_network = False

# turn this on or off to adjust capture CAPEX for retrofit
retrofit_capex = True

# amount of RDF for each type
retrofit_NGCC = 1.00
retrofit_OGCT = 1.00

# efficiency of capture
eff = 0.95

# what % of the time a plant will be active
capacity_factor = 0.95

# shrink the SAU availability by some multiplicative factor
storage_fraction = 1

# reclassify data-center gas engines as simple cycle (inherit simple cycle
# heat rate and capture cost)
genset_to_sc = False

# reclassify data-center gas engines as combined cycle (inherit combined cycle
# heat rate and capture cost)
genset_to_cc = False

# helper for returning the heat rate of a plant in MMBtu / MWh , HHV
def get_heat_rate(plant_type, capacity_per_unit, plant_subclass=None):
    if plant_type == 'combined cycle':
        return {'F': 6.38, 'H': 6.07}.get(plant_subclass, 6.27)  # NETL; EIA design fallback

    if plant_type == 'simple cycle':
        # MW-only fallback: coarse, defensible midpoints
        if capacity_per_unit >= 300:  return 9.3
        if capacity_per_unit >= 100:  return 9.6
        if capacity_per_unit >=  20:  return 10.2
        return 11.5                                     # small frames <20 MW

    if plant_type == 'gas engine':
        return 8.59 if capacity_per_unit >= 1.5 else 9.3    # sub-MW gensets degrade

    # Use combined-cycle heat rate for unclassified plants.
    print(f"\tNOTE: Read in {plant_type}, mapped to combined cycle")
    return 6.27

# cost parameters for opening a storage facility (independent of number of wells)
# capex = fixed + per-area term; O&M is a per-area annual cost. area in km^2.
storage_facility_capex_fixed = 3.5e6        # $
storage_facility_capex_per_km2 = 115000     # $ / km^2
storage_facility_om_per_km2 = 7722          # $ / km^2 / yr

# average well depth (ft) assumed for offshore SAUs, which lack a 'Middle Depth'
# value; onshore depth comes from the SAU_Table 'Middle Depth' column
offshore_depth = 6900

# fallback well depth (ft) for onshore SAUs missing a 'Middle Depth' value,
# so well cost stays defined (still flagged with a warning when used)
default_onshore_depth = 7000

# load Gulf Coast offshore SAUs, standardize columns to match the onshore schema
# optionally filter by a list of Domain Name values
def _load_gc_gdf(shp_path, csv_path, domain_names=None):
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["P50"]).reset_index(drop=True)

    gdf = gpd.read_file(shp_path)
    gdf = gdf.merge(df[["Id", "Domain Name", "P10", "P50", "P90"]], on="Id", how="inner")

    if domain_names is not None:
        gdf = gdf[gdf['Domain Name'].isin(domain_names)].reset_index(drop=True)

    # P10/P90 stand in for P5/P95; scale to Mt to match onshore schema
    gdf['P5']  = gdf['P10'] * 1e3
    gdf['P50'] = gdf['P50'] * 1e3
    gdf['P95'] = gdf['P90'] * 1e3
    gdf['SAU code'] = gdf['Domain Name']
    gdf['offshore'] = True
    gdf = gdf.to_crs(CRS_MAIN)
    return gdf

# read in sink data, loads onshore SAUs and optionally the Gulf Coast offshore SAUs.
def read_sau_data(sau_root, sau_csv_path, sau_names=None, sau_codes=None, sau_individual=None,
                  bbox=None, include_offshore=False, offshore_domains=None,
                  gc_shp_path=DATA_DIR / 'SAUs/Gulf_Offshore/final_domains.shp',
                  gc_csv_path=DATA_DIR / 'Gulf_Coast_Domains_storage.csv'):
    onshore_requested = any(x is not None for x in (sau_names, sau_codes, sau_individual, bbox))

    if onshore_requested:
        gdf = load_sau_data(sau_root, sau_csv_path, sau_names=sau_names, sau_codes=sau_codes,
                            sau_individual=sau_individual, bbox=bbox)
        gdf['offshore'] = False
        num_onshore = len(gdf)
        print(f"{num_onshore} onshore SAUs loaded in.")
    else:
        gdf = gpd.GeoDataFrame(
            columns=['SAU code', 'P5', 'P50', 'P95', 'Middle Depth', 'offshore', 'geometry'],
            geometry='geometry', crs=CRS_MAIN,
        )
        num_onshore = 0
        print("No onshore SAU filter set — skipping onshore load.")

    if include_offshore:
        gc_gdf = _load_gc_gdf(gc_shp_path, gc_csv_path, domain_names=offshore_domains)
        gc_gdf = clip_to_bbox(gc_gdf, bbox)
        gc_gdf['offshore'] = True
        gc_gdf['Middle Depth'] = np.nan  # offshore has no depth column; offshore_depth is used below
        keep = ['SAU code', 'P5', 'P50', 'P95', 'Middle Depth', 'offshore', 'geometry']
        gdf = pd.concat([gdf[keep], gc_gdf[keep]], ignore_index=True)
        gdf = gpd.GeoDataFrame(gdf, geometry='geometry', crs=CRS_MAIN)
        print(f"{len(gdf) - num_onshore} offshore SAUs loaded in.")

    sau_list = []
    for _, row in gdf.iterrows():
        code = row['SAU code']
        p5 = row['P5'] * 1e6 * storage_fraction
        p50 = row['P50'] * 1e6 * storage_fraction
        p95 = row['P95'] * 1e6 * storage_fraction
        capacity = (p5, p50, p95)
        sau_offshore = bool(row['offshore'])
        # offshore SAUs lack a depth value; fall back to the offshore_depth assumption
        depth = offshore_depth if sau_offshore else row['Middle Depth']
        if not sau_offshore and pd.isna(depth):
            print(f"  WARNING: onshore SAU {code} has no 'Middle Depth' — using fallback {default_onshore_depth} ft.")
            depth = default_onshore_depth
        sau = SAU(code, capacity, row.geometry, offshore=sau_offshore, depth=depth)
        sau_list.append(sau)

    return sau_list, gdf

# Partition SAUs by target area (km^2) or fixed region count.
def split_saus_to_sinks(sau_list, gdf, offshore=False, area=150, num_regions=None):
    sink_list = []
    for sau in sau_list:
        if num_regions is not None:
            n = num_regions
        else:
            n = int(sau.geometry.area / (area*1e6)) + 1
        centroids, areas, regions = sau.split_by_area(n)
        sau_offshore = getattr(sau, 'offshore', offshore)
        for i in range(len(areas)):
            coords = _to_lonlat.transform(*centroids[i]) # have to go back to lon/lat
            area_km2 = areas[i] / 1e6
            capex = storage_facility_capex_fixed + storage_facility_capex_per_km2 * area_km2
            om = storage_facility_om_per_km2 * area_km2
            costs = (capex, om)
            sink = Sink(f"{sau.name}_{i}", sau.name, coords, area_km2, costs, offshore=sau_offshore, depth=sau.depth)
            sink_list.append(sink)

    return sink_list

# compute CO2 produced (tonnes/year) for a power/datacenter source given its GROSS capacity in MW
# using 0.05306 tonnes per MMBtu and 8760 hours per year
def get_power_co2(capacity_mw, heat_rate, capacity_factor):
    co2 = capacity_mw * heat_rate * 0.05306 * 8760 * capacity_factor
    return co2

# compute capture costs (capital, fixed, variable) for a power/datacenter source
def get_power_cost(gross_co2, plant_type):
    # cost curve is parameterized in Mtpa, but gross_co2 comes in as tonnes/yr
    co2_mt = gross_co2 / 1e6
    # number of capture trains
    N = np.ceil(co2_mt / max_flowrate_per_train)
    # extrapolating from base of 1.734 Mtpa = $727MM; convert $MM -> dollars
    TOC = N * 727 * ((co2_mt / N) / 1.734)**0.62 * 1e6


    # O&M is 2.5% of capital, as an annual cost
    OM = 0.025 * TOC

    # variable cost has 7.70 $/tonne associated with materials
    var_materials = 7.70

    # variable cost due to electricity drop
    # also increase TOC for non combined cycle reboiler addition and
    # whatever other extra construction / manifold costs
    if plant_type == 'combined cycle':
        var_elec = 0.37 * price_of_electricity
        if retrofit_capex:
            TOC *= retrofit_NGCC
    else:
        var_elec = 0.16 * price_of_electricity
        TOC *= 1.15
        if retrofit_capex:
            TOC *= retrofit_OGCT

    variable_cost = var_materials + var_elec

    return (TOC, OM, variable_cost)

_exclusion_cache = {}


def _exclusion_key(mw_threshold, bbox):
    return (mw_threshold, bbox, gas_engines, gas_engines_in_network,
            genset_to_sc, genset_to_cc)


def datacenter_exclusion_stats(mw_threshold=0, bbox=None):
    """Gross CO2 (tonnes/year) and MW of gas engines excluded from the network."""
    key = _exclusion_key(mw_threshold, bbox)
    if key not in _exclusion_cache:
        read_datacenter_data(mw_threshold=mw_threshold, bbox=bbox)
    return dict(_exclusion_cache[key])

# Read and cost the selected GEM data-center units.
def read_datacenter_data(mw_threshold=0, bbox=None):
    if gas_engines and not gas_engines_in_network:
        raise ValueError('Gas-engine capture requires gas_engines_in_network=True.')

    df = pd.read_csv(DATA_DIR / "GEM_data_august_final.csv")
    # Fixed coords override the originals where populated (manual QA corrections)
    for coordinate in ('Latitude', 'Longitude'):
        fixed = f'{coordinate} Fixed'
        if fixed in df.columns:
            df[coordinate] = df[fixed].combine_first(df[coordinate])

    # Keep data center units only (GEM csv is already US-only, no Country/Area column)
    col = "Captive industry type"
    mask = (
        (df[col] == "data center")
        | (df[col] == "data center, industrial park")
        | (df[col] == "data center, other")
    )
    filtered = df[mask]

    # Filter by MW threshold
    filtered = filtered[filtered["Capacity (MW)"] >= mw_threshold]

    # Filter by bounding box
    if bbox:
        lon1, lat1, lon2, lat2 = bbox
        min_lon, max_lon = sorted([lon1, lon2])
        min_lat, max_lat = sorted([lat1, lat2])
        lat_long_mask = (filtered['Latitude'] >= min_lat) & (filtered['Latitude'] <= max_lat) \
            & (filtered['Longitude'] >= min_lon) & (filtered['Longitude'] <= max_lon)
        filtered = filtered[lat_long_mask]

    print(f"{len(filtered)} datacenters fit criteria of read-in")
    total_mw = 0
    excluded = {"units": 0, "co2_gross": 0.0, "capacity_mw": 0.0}

    source_list = []
    for idx, row in filtered.iterrows():
        # ignore if flagged
        if pd.notna(row['FLAG TO IGNORE']):
            continue

        name = row['Plant name'] + f"_{idx}"
        coords = (row['Longitude'], row['Latitude'])  # use weird convention for geopandas later
        plant_type = row['Technology Updated'].lower()
        capacity_mw = row['Capacity (MW)']

        # deal with changing gas engines to cc or sc: the engine count says
        # nothing about the turbines standing in their place, so just assume a
        # plant size of 500 MW (cc) or 100 MW (sc)
        if plant_type == 'gas engine' and genset_to_cc:
            plant_type = 'combined cycle'
            capacity_per_unit = 500
        elif plant_type == 'gas engine' and genset_to_sc:
            plant_type = 'simple cycle'
            capacity_per_unit = 100
        else:
            num_units = pd.to_numeric(row['Num Type'], errors='coerce')
            if pd.notna(num_units) and num_units >= 1:
                capacity_per_unit = capacity_mw / int(num_units)
            # no unit count: fall back to an assumed plant size by type
            elif plant_type == 'combined cycle':
                capacity_per_unit = 500
            elif plant_type == 'simple cycle':
                capacity_per_unit = 100
            elif plant_type == 'gas engine':
                capacity_per_unit = 2
            else:
                capacity_per_unit = capacity_mw

        # cost is sized on the gross flue-gas stream; the network only sees the captured fraction
        heat_rate = get_heat_rate(plant_type, capacity_per_unit)
        gross_co2 = get_power_co2(capacity_mw, heat_rate, capacity_factor)
        eff_co2 = gross_co2 * eff
        # Keep gas engine sites out of the network entirely if set off: no node
        # is built, so nothing is routed to them
        if plant_type == 'gas engine' and not gas_engines_in_network:
            excluded["units"] += 1
            excluded["co2_gross"] += gross_co2
            excluded["capacity_mw"] += capacity_mw
            continue
        costs = get_power_cost(gross_co2, plant_type)
        # make gas engine sites uncapturable if set off
        if not gas_engines and plant_type == 'gas engine':
            eff_co2 = 0
        total_mw += capacity_mw
        source = Source(name, coords, eff_co2, costs, co2_gross=gross_co2,
                        capacity_mw=capacity_mw, plant_type=plant_type)
        source_list.append(source)

    _exclusion_cache[_exclusion_key(mw_threshold, bbox)] = dict(excluded)

    print(f"\tData centers combined for a total capacity of {total_mw} MW.")
    print(f"\tTotal CO2 emission of {(sum([source.co2_gross for source in source_list])/1e6):.3f} Mt")
    if excluded["units"]:
        print(f"\tExcluded {excluded['units']} gas engine site(s) from the network "
              f"({excluded['capacity_mw']:,.0f} MW, "
              f"{excluded['co2_gross']/1e6:.3f} Mt CO2/yr) — not routed, "
              f"still counted in reported fleet emissions.")

    return source_list
