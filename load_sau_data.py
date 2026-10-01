from config import GIS_DATA

import glob
import os
import geopandas as gpd
import pandas as pd
from shapely.geometry import box

CRS_MAIN, CRS_WKT, TRANSFORM, TRANSFORM_DATA, ARR_SHAPE = GIS_DATA


def clip_to_bbox(gdf, bbox):
    """Clip projected SAU geometries to a longitude/latitude bounding box."""
    if bbox is None:
        return gdf
    lon1, lat1, lon2, lat2 = bbox
    min_lon, max_lon = sorted((lon1, lon2))
    min_lat, max_lat = sorted((lat1, lat2))
    clip_gdf = gpd.GeoDataFrame(
        geometry=[box(min_lon, min_lat, max_lon, max_lat)],
        crs="EPSG:4326",
    ).to_crs(CRS_MAIN)
    clip_geom = clip_gdf.geometry.iloc[0]
    gdf = gdf.copy()
    gdf["geometry"] = gdf.geometry.intersection(clip_geom)
    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].reset_index(drop=True)
    return gdf


def load_sau_data(sau_root, csv_path, sau_names=None, sau_codes=None, sau_individual=None, bbox=None):
    """Load matching SAU shapefiles and join their storage capacities and depths."""
    df = pd.read_csv(csv_path, dtype={"SAU code": str})
    df["SAU code"] = df["SAU code"].str.strip()

    # Strip commas, coerce to float
    for col in ["P5", "P50", "P95", "Mean", "Middle Depth"]:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace(",", "").str.strip(),
            errors="coerce"
        )
    # Get rid of bad rows
    df = df.dropna(subset=["P50"]).reset_index(drop=True)

    # Build list of shapefiles based on filters
    # Structure: sau_root / [SAU_Name] / [SAU_CXXXX] / *.shp
    # Each filter level can be None (match all) or a list of specific names.
    sau_name_candidates = sau_names if sau_names else ["*"]
    sau_code_candidates = sau_codes if sau_codes else ["SAU_*"]

    shp_files = []
    for name_pat in sau_name_candidates:
        for code_pat in sau_code_candidates:
            pattern = os.path.join(sau_root, name_pat, code_pat, "*.shp")
            shp_files.extend(glob.glob(pattern))

    # Optionally filter down to specific individual SAU filenames (e.g. ["SAU_C50450101"])
    if sau_individual is not None:
        indiv_set = {f"{s}.shp" for s in sau_individual}
        shp_files = [f for f in shp_files if os.path.basename(f) in indiv_set]

    shp_files = sorted(set(shp_files))
    if not shp_files:
        raise FileNotFoundError(f"No shapefiles found under {sau_root!r} with the given filters.")

    parts = []
    for shp in shp_files:
        gdf_part = gpd.read_file(shp)
        gdf_part["_src"] = os.path.splitext(os.path.basename(shp))[0]
        parts.append(gdf_part)

    gdf = pd.concat(parts, ignore_index=True)

    # get the SAU code from the table
    gdf["SAU code"] = gdf["SAU_CODE"].astype(str).str.strip()

    # merge the shapes and the data
    gdf = gdf.merge(df[["SAU code", "SAU name", "P5", "P50", "P95", "Mean", "Middle Depth"]],
                    on="SAU code", how="left")

    # set to CRS from config
    gdf = gdf.to_crs(CRS_MAIN)

    # optionally clip geometries to a lat/lon bounding box
    if bbox is not None:
        gdf = clip_to_bbox(gdf, bbox)

    return gdf

