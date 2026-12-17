from ..utilities.geo import latlon_point_to_utm_code


def latlon_to_utm_epsg(lat, lon):
    """EPSG code of the UTM zone of (lat, lon) (utilities.latlon_point_to_utm_code)."""
    return latlon_point_to_utm_code(lat, lon)
