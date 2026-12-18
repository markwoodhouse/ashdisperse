from ..utilities.geo import latlon_point_to_utm_code


def latlon_to_utm_epsg(lat, lon) -> int:
    """The EPSG code of the UTM zone of (lat, lon) (degrees), the zone the
    package works in: 326xx north of the equator, 327xx south.  Also
    ``ashdisperse.utm_epsg``."""
    return int(latlon_point_to_utm_code(float(lat), float(lon)))
