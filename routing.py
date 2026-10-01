"""Least-cost routing on the supplied cost array"""
import geopandas as gpd
from shapely.geometry import Point, shape
from shapely.ops import unary_union
import numpy as np
import rasterio
import rasterio.features
from skimage.graph import route_through_array
from functools import lru_cache
from config import GIS_DATA, DATA_DIR
CRS_MAIN, CRS_WKT, TRANSFORM, TRANSFORM_DATA, ARR_SHAPE = GIS_DATA


@lru_cache(maxsize=1)
def get_whole_cost():
    path = DATA_DIR / 'cost_arr_ds5.npy'
    arr = np.load(path, mmap_mode='r', allow_pickle=False)
    if arr.shape != ARR_SHAPE:
        raise ValueError(f'{path}: shape {arr.shape} differs from metadata {ARR_SHAPE}')
    return arr


@lru_cache(maxsize=1)
def get_mask():
    with np.load(DATA_DIR / 'region_mask.npz', allow_pickle=False) as data:
        shape = tuple(data['shape'])
        if shape != ARR_SHAPE:
            raise ValueError('Region mask shape differs from cost-grid metadata')
        return np.unpackbits(data['bits'], count=int(np.prod(shape))).reshape(shape).astype(bool)


@lru_cache(maxsize=1)
def get_land_region():
    valid = (~get_mask()).astype(np.uint8)
    polys = [shape(geom) for geom, val in
             rasterio.features.shapes(valid, transform=TRANSFORM) if val == 1]
    return unary_union(polys)


def slice_array(arr, rc1, rc2, buffer, rescale):
    row1, col1 = rc1
    row2, col2 = rc2
    arr_shape = arr.shape

    # increase subgrid to contain some buffer
    r0 = max(min(row1, row2) - buffer, 0)
    c0 = max(min(col1, col2) - buffer, 0)
    r1 = min(max(row1, row2) + buffer, arr_shape[0])
    c1 = min(max(col1, col2) + buffer, arr_shape[1])

    # make sure subgrid array isn't too skinny
    if (r1 - r0) < rescale*(c1 - c0):
        incr = (rescale*(c1 - c0) - (r1 - r0)) / 2
        r0 = max(int(r0 - incr), 0)
        r1 = min(int(r1 + incr), arr_shape[0])
    elif (c1 - c0) < rescale*(r1 - r0):
        incr = (rescale*(r1 - r0) - (c1 - c0)) / 2
        c0 = max(int(c0 - incr), 0)
        c1 = min(int(c1 + incr), arr_shape[1])

    # slice whatever array is passed
    cond_arr = arr[r0:r1, c0:c1]
    rc0 = (r0, c0)

    return cond_arr, rc0


def coords_to_rowcol(lon, lat):
    pt = gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326").to_crs(CRS_MAIN)
    x, y = pt.geometry[0].x, pt.geometry[0].y
    return rasterio.transform.rowcol(TRANSFORM, x, y)


def get_path(p1, p2, buffer, rescale, latlong=True, increase_count=0):
    full_cost = get_whole_cost()

    if latlong:
        p1, p2 = coords_to_rowcol(*p1), coords_to_rowcol(*p2)
    cost_arr, rc0 = slice_array(full_cost, p1, p2, buffer, rescale)
    r0, c0 = rc0
    start = (p1[0] - r0, p1[1] - c0)
    end = (p2[0] - r0, p2[1] - c0)

    path_rc, total_cost = route_through_array(
        cost_arr,
        start=start,
        end=end,
        fully_connected=True,   # 8-neighbor (diagonals)
        geometric=True          # diagonal steps cost more (sqrt(2))
    )

    # check if path is running into the border. if a lot, increase scale of the subgrid
    border_count = 0
    for (x,y) in path_rc:
        if x <= 10 or x >= (cost_arr.shape[0] - 10):
            border_count += 1
        if y <= 10 or y >= (cost_arr.shape[1] - 10):
            border_count += 1
    if border_count > 100 and increase_count < 4:
        increase_count += 1
        return get_path(p1, p2, buffer, rescale*2, latlong=False, increase_count=increase_count)
    elif border_count > 25 and increase_count < 4:
        increase_count += 1
        return get_path(p1, p2, buffer, rescale*1.50, latlong=False, increase_count=increase_count)

    path_rc = np.array(path_rc)

    return path_rc, total_cost, rc0

