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


@njit(cache=True)
def grid_north(lat, lon, utmcode=0):
    """(cos a, sin a) of the angle a from true north to grid north (the y
    axis of the UTM zone utmcode, or of the zone of (lat, lon) if it is not
    a UTM code), clockwise, at (lat, lon) in degrees:

        tan a = tan(lon - lon0) sin(lat),  lon0 the zone's central meridian

    (on a sphere; the ellipsoid changes a by less than 2e-5 degrees within a
    zone).  A wind (u, v) to true east and north is, on the grid,

        (u cos a - v sin a, u sin a + v cos a).

    The Fortran code (grid_north) does the same operations.  (1, 0) without
    a location."""
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return 1.0, 0.0
    if not (32601 <= utmcode <= 32660 or 32701 <= utmcode <= 32760):
        utmcode = latlon_point_to_utm_code(lat, lon)
    d = lon - (6.0 * (utmcode % 100) - 183.0)
    d = d - 360.0 * math.floor((d + 180.0) / 360.0)
    t = math.tan(d * (math.pi / 180.0)) * math.sin(lat * (math.pi / 180.0))
    c = 1.0 / math.sqrt(1.0 + t * t)
    return c, t * c
