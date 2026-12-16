import math
from numba import njit

webmerc = {'init': 'epsg:3857'}
wgs84 = {'init': 'epsg:4326'}

@njit(cache=True)
def latlon_point_to_utm_code(lat, lon):
    """EPSG code of the UTM zone of (lat, lon): zone 1 + floor((lon + 180) / 6)
    (mod 60), north (326xx) for lat >= 0, south (327xx) below."""
    zone = int(math.floor((lon + 180.0) / 6.0)) % 60 + 1
    return 32600 + zone if lat >= 0 else 32700 + zone
