"""Paths and geographic metadata for the supplied cost grid."""
from pathlib import Path
from affine import Affine
from rasterio.crs import CRS

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'Files'

# 150 m grid, downsampled 5x from the source land-cover and slope rasters.
CRS_WKT = 'PROJCS["AEA        WGS84",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]],PROJECTION["Albers_Conic_Equal_Area"],PARAMETER["latitude_of_center",23],PARAMETER["longitude_of_center",-96],PARAMETER["standard_parallel_1",29.5],PARAMETER["standard_parallel_2",45.5],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1,AUTHORITY["EPSG","9001"]],AXIS["Easting",EAST],AXIS["Northing",NORTH]]'
CRS_MAIN = CRS.from_wkt(CRS_WKT)
TRANSFORM = Affine(150.0, 0.0, -1121715.0, 0.0, -150.0, 1607025.0)
TRANSFORM_DATA = list(TRANSFORM)
ARR_SHAPE = (9031, 12922)
CELL_SIZE_M = 150.0
GIS_DATA = (CRS_MAIN, CRS_WKT, TRANSFORM, TRANSFORM_DATA, ARR_SHAPE)
