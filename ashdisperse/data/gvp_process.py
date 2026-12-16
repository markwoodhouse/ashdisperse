from functools import cache
from importlib import resources

import pandas as pd


@cache
def get_gvp_list() -> pd.DataFrame:
    """The Smithsonian GVP volcano list, one row per name.  The primary name
    of a volcano (Primary_Volcano) has its latitude and longitude; its other
    names have Primary_Name and Primary_indx, the primary one's name and row,
    and a Search_Name that gives both.  Read once, at the first call."""
    with resources.files(__package__).joinpath("GVP_Volcano_List.csv").open('r') as f:
        gvp_list = pd.read_csv(f)
    primary = gvp_list['Latitude'].notna() & gvp_list['Longitude'].notna()
    # the row of each volcano's (first) primary name
    rows = gvp_list.index[primary].to_series(index=gvp_list.loc[primary, 'Volcano_Number'])
    rows = rows[~rows.index.duplicated()]
    indx = gvp_list.index.to_series().where(primary, gvp_list['Volcano_Number'].map(rows))
    name = gvp_list.loc[indx, 'Volcano_Name'].set_axis(gvp_list.index)
    gvp_list['Search_Name'] = gvp_list['Volcano_Name'].where(
        primary, gvp_list['Volcano_Name'] + " (" + name + ")")
    gvp_list['Primary_Name'] = name
    gvp_list['Primary_indx'] = indx.astype(int).astype(object)
    gvp_list['Primary_Volcano'] = primary
    return gvp_list


def get_gvp_primary_list() -> pd.DataFrame:
    return get_gvp_list().dropna(subset=['Latitude', 'Longitude'])
