"""QGIS styles (QML) of the classes of a map (ashdisperse.maps)."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING
from xml.sax.saxutils import quoteattr

from .maps import contour_ends

if TYPE_CHECKING:
    from .maps import Classes

_HEAD = "<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>\n"


def raster_style(classes: Classes) -> str:
    """A discrete colour ramp on band 1; below the lowest class the raster is
    transparent."""
    # QGIS's class includes its upper end, and ours its lower: each upper end
    # is the number just below the next class
    ends = [repr(float(v)) for v in contour_ends(classes.levels)] + ["inf"]
    lowest = f"< {classes.number(classes.levels[0])}"
    items = [f'<item value="{ends[0]}" color="#ffffff" alpha="0" label={quoteattr(lowest)}/>']
    items += [f'<item value="{e}" color="{c}" alpha="255" label={quoteattr(t)}/>'
              for e, c, t in zip(ends[1:], classes.colours, classes.labels)]
    lo, hi = float(classes.levels[0]), float(classes.levels[-1])
    nl = "\n            "
    return f"""{_HEAD}<qgis version="3.22" styleCategories="Symbology">
  <pipe>
    <rasterrenderer type="singlebandpseudocolor" band="1" opacity="1" alphaBand="-1" nodataColor="" classificationMin="{lo!r}" classificationMax="{hi!r}">
      <rasterTransparency/>
      <rastershader>
        <colorrampshader colorRampType="DISCRETE" classificationMode="1" clip="0" minimumValue="{lo!r}" maximumValue="{hi!r}">
            {nl.join(items)}
        </colorrampshader>
      </rastershader>
    </rasterrenderer>
  </pipe>
</qgis>
"""


def _rgba(colour: str) -> str:
    return ",".join(str(int(colour[i:i + 2], 16)) for i in (1, 3, 5)) + ",255"


def _symbol(name: str, kind: str, layer: str, options: dict) -> str:
    opts = "".join(f'<Option type="QString" name="{k}" value="{v}"/>' for k, v in options.items())
    return (f'<symbol type="{kind}" name="{name}" alpha="1" clip_to_extent="1" force_rhr="0">'
            f'<layer class="{layer}" enabled="1" locked="0" pass="0"><Option type="Map">{opts}</Option></layer></symbol>')


def polygon_style(classes: Classes) -> str:
    """A filled category for each class, by the column "label"."""
    cats, symbols = [], []
    for i, (c, t) in enumerate(zip(classes.colours, classes.labels)):
        cats.append(f'<category value={quoteattr(t)} label={quoteattr(t)} symbol="{i}" render="true" type="string"/>')
        symbols.append(_symbol(str(i), "fill", "SimpleFill", dict(
            color=_rgba(c), style="solid", outline_color=_rgba(c), outline_style="solid", outline_width="0.05",
            outline_width_unit="MM", joinstyle="bevel")))
    return (f'{_HEAD}<qgis version="3.22" styleCategories="Symbology">'
            '<renderer-v2 type="categorizedSymbol" attr="label" symbollevels="0" enableorderby="0" forceraster="0">'
            f'<categories>{"".join(cats)}</categories><symbols>{"".join(symbols)}</symbols></renderer-v2>'
            '<blendMode>0</blendMode><featureBlendMode>0</featureBlendMode><layerGeometryType>2</layerGeometryType></qgis>')


def vent_style() -> str:
    """A black triangle."""
    s = _symbol("0", "marker", "SimpleMarker", dict(
        name="triangle", color="0,0,0,255", outline_color="255,255,255,255", outline_style="solid", outline_width="0.2",
        outline_width_unit="MM", size="3", size_unit="MM", scale_method="diameter"))
    return (f'{_HEAD}<qgis version="3.22" styleCategories="Symbology">'
            '<renderer-v2 type="singleSymbol" symbollevels="0" enableorderby="0" forceraster="0">'
            f'<symbols>{s}</symbols></renderer-v2><layerGeometryType>0</layerGeometryType></qgis>')


def add_styles(filename, styles: dict[str, str]) -> None:
    """Put styles {layer: QML} in a GeoPackage, in the table layer_styles
    where QGIS looks for the default style of a layer that it opens."""
    with closing(sqlite3.connect(filename)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS layer_styles (
            id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, f_table_catalog TEXT(256), f_table_schema TEXT(256),
            f_table_name TEXT(256), f_geometry_column TEXT(256), styleName TEXT(30), styleQML TEXT, styleSLD TEXT,
            useAsDefault BOOLEAN, description TEXT, owner TEXT(30), ui TEXT(30),
            update_time DATETIME DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')))""")
        db.execute("INSERT OR IGNORE INTO gpkg_contents (table_name, data_type, identifier, description) "
                   "VALUES ('layer_styles', 'attributes', 'layer_styles', '')")
        column = dict(db.execute("SELECT table_name, column_name FROM gpkg_geometry_columns"))
        for layer, qml in styles.items():
            db.execute("INSERT INTO layer_styles (f_table_catalog, f_table_schema, f_table_name, f_geometry_column, "
                       "styleName, styleQML, styleSLD, useAsDefault, description, owner) "
                       "VALUES ('', '', ?, ?, 'ashdisperse', ?, '', 1, 'AshDisperse', '')", (layer, column[layer], qml))
