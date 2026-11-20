# -*- coding: utf-8 -*-
import datetime
import os
import tkinter as tk
from tkinter.filedialog import askopenfilename

import numpy as np
from numba import njit

from ..met import ERA5, GFSArchive, GFSForecast, NetcdfMet, load_met, met, save_met
from ..params import (EmissionParameters, GrainParameters, MetParameters,
                      ModelParameters, OutputParameters, Parameters,
                      PhysicalParameters, SolverParameters, SourceParameters,
                      Suzuki_k_from_peak, Suzuki_peak_from_k, load_parameters,
                      save_parameters, set_Kappa_v)
from ..queryreport import (print_text, print_title, print_warning,
                           query_change_value, query_choices, query_datetime,
                           query_latlon, query_met_file, query_set_value,
                           query_yes_no)
from ..utilities import latlon_point_to_utm_code, string_to_datetime


def print_grain_parameters(grain_params):
    """Prints the grain classes in GrainParameters object.

    This function prints a nicely formatted description of a GrainParameters
    object.

    Args:
        grain_params: a GrainParameters instance.

    Raises:
        ValueError: if grain_params in not a GrainParameters instance.
    """
    if not isinstance(grain_params, GrainParameters):
        raise ValueError(
            "in print_grain_parameters," + " argument must be a GrainParameters object"
        )

    print_title("Grain parameters for AshDisperse")
    print_text("  Number of grain classes, N_grains = {}".format(grain_params.bins))
    for j, (diam, density, prop) in enumerate(
        zip(grain_params.diameter, grain_params.density, grain_params.proportion)
    ):
        print_text("  Grain class {}".format(j))
        print_text("    Grain diameter = {} m".format(diam))
        print_text("    Grain density = {} kg/m^3".format(density))
        print_text("    Proportion = {}".format(prop))
    print_text("********************")


def print_emission_parameters(emission_params):
    """Prints the emission profiles in EmissionParameters object.

    This function prints a nicely formatted description of a EmissionParameters
    object.

    Args:
        emission_params: a EmissionParameters instance.

    Raises:
        ValueError: if emission_params in not a EmissionParameters instance.
    """
    if not isinstance(emission_params, EmissionParameters):
        raise ValueError(
            "in print_emission_parameters," + " argument must be a EmissionParameters object"
        )

    print_title("Emission parameters for AshDisperse")
    print_text("  Number of emission profiles = {}".format(emission_params.len()))
    for j, (lower, upper, profile, Suzuki_k) in enumerate(
        zip(emission_params.lower, emission_params.upper, emission_params.profile, emission_params.Suzuki_k)
    ):
        print_text(f"  Emission profile for grain class {j}")
        print_text(f"    Lower altitude = {lower} m")
        print_text(f"    Upper altitude = {upper} m")
        if profile==0:
            print_text("    Profile type = 0 (Suzuki)")
            print_text(f"    Suzuki k = {Suzuki_k}")
            print_text(f"    Suzuki peak = {Suzuki_peak_from_k(Suzuki_k, lower, upper)}")
        else:
            print_text("    Profile type = 1 (Uniform)")
    print_text("********************")


def print_model_parameters(model_params):
    """Prints the model parameters in the ModelParameters object.

    This function prints a nicely formatted description of a ModelsParameters
    object.

    Args:
        model_params: a ModelParameters instance.

    Raises:
        ValueError: if grain_params in not a GrainParameters instance.
    """

    print_title("Model parameters for AshDisperse")
    print_text("  Settling speed scale = {} ".format(model_params.SettlingScale))
    print_text("  Velocity ratio = {} ".format(model_params.Velocity_ratio))
    # print_text("  x and y scale = {} ".format(model_params.xyScale))
    print_text("  x scale = {} ".format(model_params.xScale))
    print_text("  y scale = {} ".format(model_params.yScale))
    print_text("  Lx = {} ".format(model_params.Lx))
    print_text("  Ly = {} ".format(model_params.Ly))
    print_text("  concentration scale = {} ".format(model_params.cScale))
    print_text("  source flux scale = {} ".format(model_params.QScale))
    print_text("  Peclet number = {} ".format(model_params.Peclet_number))
    print_text("  Diffusion ratio = {} ".format(model_params.Diffusion_ratio))
    print_text("********************")


def print_output_parameters(output_params):
    print_title("Output parameters for AshDisperse")
    print_text("  Altitudes = {} m ".format(output_params.altitudes))
    print_text("********************")


def print_physical_parameters(physical_params):
    print_title("Physical parameters for AshDisperse")
    print_text(
        "  Horizontal diffusion coefficient Kappa_h = {} m^2/s ".format(
            physical_params.Kappa_h
        )
    )
    print_text(
        "  Vertical diffusion coefficient Kappa_v = {} m^2/s ".format(
            physical_params.Kappa_v if physical_params.Kappa_v_z.size == 0
            else "{} at z = {} m".format(list(physical_params.Kappa_v_values),
                                         list(physical_params.Kappa_v_z))
        )
    )
    print_text("  Gravitational acceleration g = {} m/s^2 ".format(physical_params.g))
    print_text("  Viscosity of air mu = {} kg/m/s ".format(physical_params.mu))
    print_text("********************")


def print_solver_parameters(solver_params):
    print_title("Solver parameters for AshDisperse")
    print_text("  Dimensionless domain size in x, domX = {}".format(solver_params.domX))
    print_text("  Dimensionless domain size in y, domY = {}".format(solver_params.domY))
    print_text(
        "  Minimum resolution in z, minN = {}, (minN_log2 = {})".format(
            solver_params.minN, solver_params.minN_log2
        )
    )
    print_text(
        "  Maximum resolution in z, maxN = {}, (maxN_log2 = {})".format(
            solver_params.maxN, solver_params.maxN_log2
        )
    )
    print_text("  Number of Chebyshev iterates = {}".format(solver_params.chebIts))
    print_text(
        "  Tolerance for Chebyshev series, epsilon = {}".format(solver_params.epsilon)
    )
    print_text(
        "  Resolution in x, Nx = {}, (Nx_log2 = {})".format(
            solver_params.Nx, solver_params.Nx_log2
        )
    )
    print_text(
        "  Resolution in y, Ny = {}, (Ny_log2 = {})".format(
            solver_params.Ny, solver_params.Ny_log2
        )
    )
    print_text("********************")


def print_source_parameters(source_params):
    """Print source parameters.

    Args:
        source_params (SourceParameters): A SourceParameters object
    """
    if not isinstance(source_params, SourceParameters):
        raise ValueError(
            "input to print_source_parameters must be a 'SourceParameters'"
            + " instance"
        )
    print_title("Source parameters for AshDisperse")
    print_text("  Mass eruption rate MER = {} kg/s".format(source_params.MER))
    print_text(
        "  Eruption duration = {} ".format(
            str(datetime.timedelta(seconds=source_params.MER))
        )
    )
    print_text("  Plume height H = {} m".format(source_params.PlumeHeight))
    print_text("  Gaussian source radius = {} m".format(source_params.radius))
    print_text("********************")


def set_grain_parameters(params_set, printout=True):
    """Set grain parameters for AshDisperse.

    The Parameters class object stores the parameters required for the model.
    set_grain_parameters runs a series of command line inputs to initialize
    the GrainParameters element of the Parameters object.

    Args:
        params_set (Parameters): The Parameters object to initialize.
        printout (bool, optional): Print GrainParameters after setup.

    Returns:
        params_set (Parameters): An updated Parameters object.

    Raises:
        ValueError: If 'params_set' is not a Parameters object.
                    If user inputs a negative diameter.
                    If user inputs a negative density.
                    If user inputs a proportion outside of [0,1).
                    If user inputs a proportion that is too large.
                    If grain parameters are not valid according to validate()
                        method of GrainParameters.
    """
    if not isinstance(params_set, Parameters):
        raise ValueError(
            "input to set_grain_parameters must be a 'Parameters' instance"
        )

    params_set.grains = GrainParameters()

    grain_bins = query_set_value("  Number of grain classes: ", answer_type=int)
    
    combined_prop = 0
    grains_added = 0
    while grains_added < grain_bins:
        print_title("Add grain class")
        grain_diam = query_set_value("  Grain diameter (m): ", answer_type=float)
        if grain_diam <= 0:
            raise ValueError("Grain diameter must be positive")
        grain_density = query_set_value("  Grain density (kg/m^3): ", answer_type=float)
        if grain_density <= 0:
            raise ValueError("Grain density must be positive")
        grain_proportion = query_set_value(
            "  Grain class proportion (0--{}): ".format(1 - combined_prop),
            answer_type=float,
        )
        if grain_proportion <= 0 or grain_proportion > 1:
            raise ValueError("Grain proportion must be between 0 and 1")
        combined_prop += grain_proportion
        params_set.grains.add_grain(grain_diam, grain_density, grain_proportion)
        grains_added += 1
    
    try:
        params_set.grains.validate()
    except ValueError as error:
        raise ValueError(f"Grain classes not valid: {error}") from error
    if printout:
        print_grain_parameters(params_set.grains)
    return params_set


def set_emission_parameters(params_set, printout=True):
    """Set emission parameters for AshDisperse.

    The Parameters class object stores the parameters required for the model.
    set_emission_parameters runs a series of command line inputs to initialize
    the EmissionParameters element of the Parameters object.

    set_emission_parameters should be called after set_grain_parameters

    Args:
        params_set (Parameters): The Parameters object to initialize.
        printout (bool, optional): Print EmissionParameters after setup.

    Returns:
        params_set (Parameters): An updated Parameters object.

    Raises:
        ValueError: If 'params_set' is not a Parameters object.
                    If 'params_set' does not have a GrainParameters element.
                    If user inputs a negative lower altitude.
                    If user inputs a negative upper altitude.
                    If user inputs a upper altitude < lower altitude.
                    If user inputs a negative Suzuki_k.
                    If user inputs a negative Suzuki_peak.
                    If user inputs a Suzuki_peak < lower altitude.
                    If user inputs a Suzuki_peak > upper altitude.
    """
    if not isinstance(params_set, Parameters):
        raise ValueError(
            "input to set_emission_parameters must be a 'Parameters' instance"
        )
    
    if not isinstance(params_set.grains, GrainParameters):
        raise ValueError(
            "input to set_emission_parameters must be a 'Parameters' instance "\
            "with GrainParameters set"
        )

    if params_set.grains.bins<1:
        raise ValueError(
            "input to set_emission_parameters must be a called after grains have been set\n" \
            f"Input currently has {params_set.grains.bins} grain classes."
        )

    params_set.emission = EmissionParameters()

    Ngrains = params_set.grains.bins

    if Ngrains == 1:
        single_profile = True
    else:
        single_profile = query_yes_no("Use a single emission profile for all grain classes?", default="yes")

    if single_profile:
        N = 1
    else:
        N = Ngrains

    profiles_added = 0
    while profiles_added < N:
        # profile = query_choices("  Select emission profile (0 = Suzuki, 1 = Uniform): ", choices=["0", "1"], default="0")
        profile = 0 # Currently only Suzuki
        profile = int(profile)

        lower = query_change_value("  Lower altitude for emission (m): ", answer_type=float, default=0., lower=0., upper=params_set.source.PlumeHeight)

        upper = query_change_value("  Upper altitude for emission (m): ", answer_type=float, default=params_set.source.PlumeHeight, lower=lower, upper=params_set.source.PlumeHeight)

        if profile==0:
            suzuki_choice = query_choices(
                "  Select Suzuki emission profile parameter: ",
                choices=["k", "peak"],
                default="k",
            )
            if suzuki_choice == "k":
                Suzuki_k = query_change_value(
                    "  Suzuki emission profile k-parameter",
                    default=10.0,
                    lower=0.,
                    answer_type=float,
                )
            else:
                Suzuki_peak = query_change_value(
                    "  Suzuki emission profile peak altitude (m)",
                    default=Suzuki_peak_from_k(10., lower, upper),
                    lower = lower,
                    upper = upper,
                    answer_type=float,
                )
                Suzuki_k = Suzuki_k_from_peak(Suzuki_peak, lower, upper)
        else:
            Suzuki_k = 0

        params_set.emission.add_profile(lower, upper, profile, Suzuki_k)
        profiles_added += 1

    if single_profile and Ngrains>1:
        for j in range(1,Ngrains):
            params_set.emission.add_profile(lower, upper, profile, Suzuki_k)
    
    if printout:
        print_emission_parameters(params_set.emission)
    return params_set


def set_output_parameters(params_set, printout=False):
    """Set output parameters for AshDisperse.

    The Parameters class object stores the parameters required for the model.
    set_output_parameters runs a series of command line inputs to initialize
    the OutputParameters element of the Parameters object.

    Args:
        params_set (Parameters): The Parameters object to initialize.
        printout (bool, optional): Print GrainParameters after setup.

    Returns:
        params_set (Parameters): An updated Parameters object.

    Raises:
        ValueError: If 'params_set' is not a Parameters object

    TODO (Mark): Add validation of parameters.
    """
    if not isinstance(params_set, Parameters):
        raise ValueError(
            "input to set_output_parameters must be a 'Parameters' instance"
        )
    params_set.output.start = query_change_value(
        "  Lower altitude", default=params_set.output.start, answer_type=float
    )
    params_set.output.stop = query_change_value(
        "  Upper altitude", default=params_set.output.stop, answer_type=float
    )
    params_set.output.step = query_change_value(
        "  Altitude step", default=params_set.output.step, answer_type=float
    )

    params_set.output.set_altitudes()

    if printout:
        print_output_parameters(params_set.output)

    return params_set


def set_parameters():
    """Interface to set Parameters for AshDisperse.

    The Parameters class object stores the parameters required for the model.
    set_parameters runs a series of command line inputs to initialize
    the Parameters object.

    Args:
        None

    Returns:
        params_set (Parameters): A Parameters object.

    """
    print_title("Set parameters for AshDisperse")
    params_set = Parameters()

    print_title("Set source parameters")
    params_set = set_source_parameters(params_set)

    print_title("Set grain parameters")
    params_set = set_grain_parameters(params_set)

    print_title("Set emission parameters")
    params_set = set_emission_parameters(params_set)

    print_title("Set solver parameters")
    params_set.solver = SolverParameters()
    print_solver_parameters(params_set.solver)
    solver_change = query_yes_no("Change solver parameters?", default="no")
    if solver_change:
        params_set = set_solver_parameters(params_set)

    print_title("Set physical parameters")
    params_set.physical = PhysicalParameters()
    print_physical_parameters(params_set.physical)
    physical_change = query_yes_no("Change physical parameters?", default="no")
    if physical_change:
        params_set = set_physical_parameters(params_set)

    print_title("Set output parameters")
    params_set.output = OutputParameters(
        start=0,
        stop=1.1 * params_set.source.PlumeHeight,
        step=1.1 * params_set.source.PlumeHeight / 10,
    )
    print_output_parameters(params_set.output)
    output_change = query_yes_no("Change output parameters?", default="no")
    if output_change:
        params_set = set_output_parameters(params_set)
    else:
        params_set.output.set_altitudes()

    return params_set


def set_physical_parameters(params_set, printout=False):
    """Set physical parameters for AshDisperse.

    The Parameters class object stores the parameters required for the model.
    set_physical_parameters runs a series of command line inputs to initialize
    the PhysicalParameters element of the Parameters object.

    Args:
        params_set (Parameters): The Parameters object to initialize.
        printout (bool, optional): Print GrainParameters after setup.

    Returns:
        params_set (Parameters): An updated Parameters object.

    Raises:
        ValueError: If 'params_set' is not a Parameters object

    TODO (Mark): Add validation of parameters.
    """
    if not isinstance(params_set, Parameters):
        raise ValueError(
            "input to set_physical_parameters must be a 'Parameters' instance"
        )

    params_set.physical.Kappa_h = query_change_value(
        "  Horizontal diffusion coefficient, kappa_h",
        default=params_set.physical.Kappa_h,
        answer_type=float,
    )
    if params_set.physical.Kappa_v_z.size == 0:   # (a profile is kept as it is)
        set_Kappa_v(params_set.physical, query_change_value(
            "  Vertical diffusion coefficient, kappa_v",
            default=params_set.physical.Kappa_v,
            answer_type=float,
        ))
    params_set.physical.g = query_change_value(
        "  Gravitational acceleration, g",
        default=params_set.physical.g,
        answer_type=float,
    )
    params_set.physical.mu = query_change_value(
        "  Viscosity of air, mu", default=params_set.physical.mu, answer_type=float
    )

    if printout:
        print_solver_parameters(params_set.solver)

    return params_set


def set_source_parameters(params_set):
    """Set source parameters for AshDisperse.

    The Parameters class object stores the parameters required for the model.
    set_source_parameters runs a series of command line inputs to initialize
    the SourceParameters element of the Parameters object.

    Args:
        params_set (Parameters): The Parameters object to initialize.

    Returns:
        params_set (Parameters): An updated Parameters object.

    Raises:
        ValueError: If 'params_set' is not a Parameters object
    """
    if not isinstance(params_set, Parameters):
        raise ValueError(
            "input to set_source_parameters must be a 'Parameters' instance"
        )

    name, lat, lon = query_latlon()
    if name is None:
        name = ""
    
    if lat is None:
        raise ValueError("lat is not set")
    
    if lon is None:
        raise ValueError("lon is not set")
    
    params_set.source = SourceParameters(
        lat, lon, latlon_point_to_utm_code(lat, lon), name=name
    )

    params_set.source.MER = query_change_value(
        "  Mass eruption rate", default=1e6, answer_type=float, lower=0., upper=None
    )
    params_set.source.duration = query_change_value(
        "  Eruption duration", default=5*3600., answer_type=float
    )
    params_set.source.PlumeHeight = query_change_value(
        "  Plume height", default=10e3, answer_type=float
    )
    params_set.source.radius = query_change_value(
        "  Gaussian source radius", default=10e3, answer_type=float
    )
    return params_set


def set_solver_parameters(params_set, printout=False):
    """Set solver parameters for AshDisperse.

    The Parameters class object stores the parameters required for the model.
    set_solver_parameters runs a series of command line inputs to initialize
    the SolverParameters element of the Parameters object.

    Args:
        params_set (Parameters): The Parameters object to initialize.
        printout (bool, optional): Print GrainParameters after setup.

    Returns:
        params_set (Parameters): An updated Parameters object.

    Raises:
        ValueError: If 'params_set' is not a Parameters object

    TODO (Mark): Add validation of parameters.
    """
    if not isinstance(params_set, Parameters):
        raise ValueError(
            "input to set_solver_parameters must be a 'Parameters' instance"
        )

    params_set.solver.domX = query_change_value(
        "  Dimensionless domain size in x, domX",
        default=params_set.solver.domX,
        answer_type=float,
    )
    params_set.solver.domY = query_change_value(
        "  Dimensionless domain size in y, domY",
        default=params_set.solver.domY,
        answer_type=float,
    )
    params_set.solver.minN_log2 = query_change_value(
        "  Minimum resolution in z, log2(minN)",
        default=params_set.solver.minN_log2,
        answer_type=int,
    )
    params_set.solver.maxN_log2 = query_change_value(
        "  Maximum resolution in z, log2(maxN)",
        default=params_set.solver.maxN_log2,
        answer_type=int,
    )
    params_set.solver.epsilon = query_change_value(
        "  Tolerance for Chebyshev series, epsilon",
        default=params_set.solver.epsilon,
        answer_type=float,
    )
    params_set.solver.fft_tol = query_change_value(
        "  Tolerance for FFT terms, fft_tol",
        default=params_set.solver.fft_tol,
        answer_type=float,
    )
    params_set.solver.Nx_log2 = query_change_value(
        "  Resolution in x, log2(Nx)",
        default=params_set.solver.Nx_log2,
        answer_type=int,
    )
    params_set.solver.Ny_log2 = query_change_value(
        "  Resolution in y, log2(Ny)",
        default=params_set.solver.Ny_log2,
        answer_type=int,
    )

    # params_set.solver.rk = query_yes_no("  Use Runge-Kutta solver?", default="no")
    # if params_set.solver.rk:
    #     params_set.solver.rtol = query_change_value(
    #         "  Runge-Kutta relative error tolerance, rtol",
    #         default=params_set.solver.rtol,
    #         answer_type=float,
    #     )
    #     params_set.solver.maxStep = query_change_value(
    #         "  Runge-Kutta maximum step size, maxStep",
    #         default=params_set.solver.maxStep,
    #         answer_type=float,
    #     )

    if printout:
        print_solver_parameters(params_set.solver)

    return params_set


MET_SOURCES = ("interface", "local", "gfs", "gfs-archive", "ecmwf")

#: where each downloading source writes its met data by default
DEFAULT_MET_FILES = {"ecmwf": "./MetData/era5_download.nc",
                     "gfs": "./MetData/gfs_download.nc",
                     "gfs-archive": "./MetData/gfs_archive_download.nc"}


def _as_datetime(value):
    """A datetime from a datetime or a "yyyy-mm-dd hh:mm" string."""
    if isinstance(value, datetime.datetime):
        return value
    if isinstance(value, str):
        return string_to_datetime(value)
    raise TypeError(f"datetime must be a datetime or a 'yyyy-mm-dd hh:mm' string, not {type(value).__name__}")


def set_met(params_set, source="interface", datetime=None, met_filename=None, gui=False,
            quiet=None):
    """Meteorological data (a MetData) at the source of params_set.

    Args:
        params_set: Parameters (the source latitude and longitude are used).
        source: "interface" (interactive prompts; gui=True for a file
            dialog), "local" (a NetCDF file, met_filename), or a download
            to met_filename: "gfs" (the GFS forecast on the UCAR THREDDS
            server, which keeps about the last two weeks), "gfs-archive"
            (the GFS on AWS, from 2021) or "ecmwf" (ERA5 from the Copernicus
            CDS, which needs a ~/.cdsapirc).  A downloaded file can be used
            again with source="local".
        datetime: time of the met data, a datetime or "yyyy-mm-dd hh:mm";
            required for every source but "interface".
        met_filename: the NetCDF file: "local", required; for a download,
            default ``DEFAULT_MET_FILES[source]`` (in ./MetData).
        gui: use a tkinter file dialog ("interface").
        quiet: do not print what is read or downloaded (default:
            ``ashdisperse.met.set_quiet``'s setting, which is not quiet).
            Problems are still reported, as warnings.

    Raises:
        ValueError: an unknown source, a missing datetime or met_filename,
            or (for "local") a time or position outside the file.
    """
    if source not in MET_SOURCES:
        raise ValueError(f"set_met: source must be one of {', '.join(map(repr, MET_SOURCES))}, not {source!r}")
    if source == "interface":
        return _set_met_interface(params_set, gui=gui)
    if datetime is None:
        raise ValueError(f"set_met: datetime must be given when source={source!r}")
    met_datetime = _as_datetime(datetime)
    lat, lon = params_set.source.latitude, params_set.source.longitude
    if source == "local":
        if met_filename is None:
            raise ValueError("set_met: met_filename must be given when source='local'")
        nc_data = _get_local_netcdf_met(met_filename, quiet=quiet)
        # raises ValueError if the location or time is outside the file
        return _extract_local_netcdf_met(nc_data, lat, lon, met_datetime)
    get = {"gfs": _get_gfs_met, "gfs-archive": _get_gfs_archive, "ecmwf": _get_ecmwf_met}[source]
    return get(lat, lon, met_datetime, met_filename=met_filename or DEFAULT_MET_FILES[source],
               quiet=quiet)


def set_met_parameters(params_set, met_set):

    params_set.grains.validate()   # (the settling speeds below need valid grains)

    wind_speed = met_set.max_wind_speed(params_set.source.PlumeHeight)

    settling_speed = met_set.calculate_settling_speed_value(params_set, 0.0)

    params_set.met = MetParameters(wind_speed, settling_speed)

    return params_set


#: with an area of interest (solver.interest_radius), each grain class's
#: emission is cut at the height above which its ash lands beyond this
#: multiple of the radius (a margin for diffusion, which spreads ash from
#: just above the cut back inside)
INTEREST_MARGIN = 1.5

# Emission bands (emission_bands): a band of release heights landing inside
# the area of interest above the first that lands outside is modelled only
# if it holds at least EMISSION_BAND_MIN of its class's mass, and at most
# MAX_EMISSION_GAPS bands are cut out below the top (as the Fortran code).
EMISSION_BAND_MIN = 1e-3
MAX_EMISSION_GAPS = 8


@njit(cache=True)
def _settling_trajectory(params, met, grain_i, H):
    """The advected settling trajectory of grain class grain_i from height H
    (the plume top, or the top of the class's emission) to the ground,

        dx/dz = -U(z)/ws(z),  dy/dz = -V(z)/ws(z),  dt/dz = -1/ws(z),
        x(H) = y(H) = t(H) = 0,

    by classical RK4 with ceil(H/10) equal steps (at most 10 m).  The right
    side does not depend on (x, y, t), so this is Simpson's rule.  The
    Fortran code (dispersal_distance) uses the same steps and the same
    order of operations, so the two give the same domain scales: the winds
    are piecewise linear between met levels, so any integrator is only
    accurate to about 1e-7 here, and two different ones (solve_ivp RK45 was
    used before) disagree by that much, which set the Fortran and Python
    results 1e-6 apart."""
    n = max(1, int(np.ceil(H / 10.0)))
    h = -H / n
    zs = np.empty(n + 1)
    xs = np.zeros(n + 1)
    ys = np.zeros(n + 1)
    zs[0] = H
    x = 0.0
    y = 0.0
    t = 0.0
    for s in range(n):
        z = H + s * h
        w1 = met.settling_speed_for_grain_class_value(params, grain_i, z)
        w2 = met.settling_speed_for_grain_class_value(params, grain_i, z + 0.5 * h)
        w4 = met.settling_speed_for_grain_class_value(params, grain_i, z + h)
        u1 = -met.wind_U_value(z) / w1
        u2 = -met.wind_U_value(z + 0.5 * h) / w2
        u4 = -met.wind_U_value(z + h) / w4
        v1 = -met.wind_V_value(z) / w1
        v2 = -met.wind_V_value(z + 0.5 * h) / w2
        v4 = -met.wind_V_value(z + h) / w4
        x = x + h / 6.0 * (u1 + 2.0 * u2 + 2.0 * u2 + u4)
        y = y + h / 6.0 * (v1 + 2.0 * v2 + 2.0 * v2 + v4)
        t = t + h / 6.0 * (-1.0 / w1 + 2.0 * (-1.0 / w2) + 2.0 * (-1.0 / w2) + (-1.0 / w4))
        zs[s + 1] = H + (s + 1) * h
        xs[s + 1] = x
        ys[s + 1] = y
    return xs, ys, zs, t


def advected_settling_trajectories(params, met, tops=None) -> list[dict[str, np.typing.NDArray]]:
    """The advected settling trajectory of each grain class from the plume
    top (or tops[j], m) to the ground (_settling_trajectory): dicts of x, y
    (m) at the heights z (m, from the top down to 0) and the settling time T
    (s)."""
    trajectories = []
    for j in range(params.grains.bins):
        top = params.source.PlumeHeight if tops is None else float(tops[j])
        x, y, z, T = _settling_trajectory(params, met, j, top)
        trajectories.append({'x': x, 'y': y, 'z': z, 'T': T})
    return trajectories


def interest_region(solver):
    """Where the modelled ash may land, as a function of the landing points
    (x, y) (m from the vent) giving True outside it, and a description: the
    area of interest's box (solver.interest_extent) padded on every side by
    (INTEREST_MARGIN - 1) times the distance of its furthest corner from the
    vent, else the disc of INTEREST_MARGIN times solver.interest_radius."""
    if solver.interest_extent.size == 4:
        x0, x1, y0, y1 = (float(e) for e in solver.interest_extent)
        far = max(np.hypot(x, y) for x in (x0, x1) for y in (y0, y1))
        m = (INTEREST_MARGIN - 1.0) * far
        return ((lambda x, y: (x < x0 - m) | (x > x1 + m) | (y < y0 - m) | (y > y1 + m)),
                f"outside the area of interest's box padded by {m/1e3:.0f} km")
    reach = INTEREST_MARGIN * solver.interest_radius
    return ((lambda x, y: np.hypot(x, y) > reach),
            f"beyond {reach/1e3:.0f} km ({INTEREST_MARGIN:g} x interest_radius)")


def interest_half_widths(solver):
    """The half-widths (m, in x and y) a domain centred on the vent needs to
    hold everywhere the modelled ash may land (interest_region): the padded
    box of solver.interest_extent, or INTEREST_MARGIN times
    solver.interest_radius; None without an area of interest."""
    if solver.interest_extent.size == 4:
        x0, x1, y0, y1 = (float(e) for e in solver.interest_extent)
        m = (INTEREST_MARGIN - 1.0) * max(np.hypot(x, y) for x in (x0, x1) for y in (y0, y1))
        return max(abs(x0 - m), abs(x1 + m)), max(abs(y0 - m), abs(y1 + m))
    if solver.interest_radius > 0:
        r = INTEREST_MARGIN * float(solver.interest_radius)
        return r, r
    return None


def emission_cuts(params, met, returning=False):
    """Per grain class, the height (m) above which its emission is cut for
    the area of interest (solver.interest_extent or interest_radius): the
    highest release height at and below which all of its ash lands inside
    interest_region (its advected settling trajectory; ash released at z
    lands displaced by the trajectory's travel from z to the ground).  The
    plume top where all of it does.

    With returning=True, returns (cuts, back): back[j] is the fraction of
    class j's emitted mass released above its cut that lands back inside
    interest_region (the landing point, as a function of the release
    height, can leave the region and come back when the wind turns with
    height).  The single cut drops that mass, which the model then misses
    inside the region.  The release heights are those of the trajectory's
    steps (10 m at most): the layer between two of them counts as landing
    inside when the upper one does (as the Fortran emission_cuts)."""
    H = params.source.PlumeHeight
    outside, _ = interest_region(params.solver)
    cuts = np.full(params.grains.bins, H)
    back = np.zeros(params.grains.bins)
    for j in range(params.grains.bins):
        x, y, z, _ = _settling_trajectory(params, met, j, H)
        far = outside(x[-1] - x, y[-1] - y)[::-1]       # releases from the ground up
        if far.any():
            k = int(np.argmax(far))
            zr = z[::-1]
            cuts[j] = zr[k - 1] if k > 0 else 0.0
            if returning:
                for r in range(k + 1, zr.size):
                    if not far[r]:
                        back[j] += (distal_fraction(params, j, zr[r - 1])
                                    - distal_fraction(params, j, zr[r]))
    return (cuts, back) if returning else cuts


def emission_bands(params, met):
    """Per grain class, the release heights (m) whose ash lands inside
    interest_region, as (cuts, gaps, lost): emission above cuts[j] and in
    the bands gaps[j, i] = (bottom, top) (emission at bottom < z <= top;
    unused bands have bottom = top) is cut out, the rest modelled
    (model.set_emission_cut, set_emission_gaps).  Unlike emission_cuts,
    the ash released above the first height landing outside that lands
    back inside (the wind turning with height) is kept: in each band of
    release heights landing inside that holds at least EMISSION_BAND_MIN of
    the class's mass, at most MAX_EMISSION_GAPS gaps below the top (the
    bands with the least mass are cut out with the rest).  lost[j] is the
    fraction of class j's mass that lands inside but is cut out so.  The
    release heights are those of the trajectory's steps (10 m at most): the
    layer between two of them lands inside when the upper one does (as
    emission_cuts and the Fortran emission_bands).  The gaps are clipped
    to the emission (lower to upper); gaps has shape (bins, ng, 2), ng >= 0
    the most any class needs."""
    H = params.source.PlumeHeight
    outside, _ = interest_region(params.solver)
    bins = params.grains.bins
    cuts = np.full(bins, H)
    lost = np.zeros(bins)
    per = [[] for _ in range(bins)]
    for j in range(bins):
        x, y, z, _ = _settling_trajectory(params, met, j, H)
        far = outside(x[-1] - x, y[-1] - y)[::-1]       # releases from the ground up
        if not far.any():
            continue
        zr = z[::-1]
        lo, up = params.emission.lower[j], params.emission.upper[j]

        def mass(a, b):
            return distal_fraction(params, j, a) - distal_fraction(params, j, b)

        # bands of layers (zr[r-1], zr[r]] landing inside (far[r] False), from the ground up
        bands = []
        r = 1
        while r < zr.size:
            q = r
            while q + 1 < zr.size and far[q + 1] == far[r]:
                q += 1
            if not far[r]:
                bands.append([zr[r - 1], zr[q]])
            r = q + 1
        if not bands or bands[0][0] > zr[0]:
            bands.insert(0, [zr[0], zr[0]])             # the first layer lands outside
        # the bands above the first, with too little mass or the least
        upper_bands = [b for b in bands[1:] if mass(*b) >= EMISSION_BAND_MIN]
        while len(upper_bands) > MAX_EMISSION_GAPS:
            upper_bands.remove(min(upper_bands, key=lambda b: mass(*b)))
        lost[j] = sum(mass(*b) for b in bands[1:]) - sum(mass(*b) for b in upper_bands)
        kept = [bands[0]] + upper_bands
        cuts[j] = kept[-1][1]
        if cuts[j] <= lo:
            continue                                    # no source at all
        for b0, b1 in zip(kept[:-1], kept[1:]):
            a, b = max(b0[1], lo), min(b1[0], up)
            if b > a:
                per[j].append((a, b))
    ng = max(len(g) for g in per)
    gaps = np.zeros((bins, ng, 2))
    for j in range(bins):
        for i, g in enumerate(per[j]):
            gaps[j, i] = g
    return cuts, gaps, lost


def cut_fraction(params, grain_i) -> float:
    """The fraction of grain class grain_i's emitted mass the emission cut
    and gaps (model.emission_cut, emission_gaps) drop."""
    m = params.model
    if m.emission_cut.size == 0:
        return 0.0
    f = distal_fraction(params, grain_i, m.emission_cut[grain_i])
    if m.emission_gaps.shape[0] > 0:
        for a, b in m.emission_gaps[grain_i]:
            if b > a:
                f += distal_fraction(params, grain_i, a) - distal_fraction(params, grain_i, b)
    return f


def distal_fraction(params, grain_i, top) -> float:
    """The fraction of grain class grain_i's emitted mass above top (m): the
    ash an emission cut drops (exact: the Suzuki profile k^2 u exp(-k u),
    u = 1 - xi, has the cumulative 1 - (1 + k u) exp(-k u))."""
    lo, up = params.emission.lower[grain_i], params.emission.upper[grain_i]
    if top >= up:
        return 0.0
    if top <= lo:
        return 1.0
    if params.emission.profile[grain_i] != 0:
        return float((up - top) / (up - lo))
    k = params.emission.Suzuki_k[grain_i]
    u = (up - top) / (up - lo)
    return float((1.0 - (1.0 + k * u) * np.exp(-k * u)) / (1.0 - (1.0 + k) * np.exp(-k)))


def estimate_dispersal_distance(params, met, tops=None) -> np.typing.NDArray:
    """Per grain class, the (x, y) extent (m) of its advected settling
    trajectory from the plume top (or tops[j]), or the diffusion distance
    10 sqrt(Kappa_h T) if larger."""
    dispersal_distance = np.zeros((params.grains.bins,2))

    trajectories = advected_settling_trajectories(params, met, tops)

    for j in range(params.grains.bins):

        diffusion_distance = 10.0*np.sqrt(params.physical.Kappa_h*trajectories[j]['T'])

        dispersal_distance[j,0] = np.maximum(np.max(np.abs(trajectories[j]['x'])), diffusion_distance)
        dispersal_distance[j,1] = np.maximum(np.max(np.abs(trajectories[j]['y'])), diffusion_distance)
    return dispersal_distance


def set_model_parameters(params, met, square=False):

    xScale = np.zeros((params.grains.bins))
    yScale = np.zeros((params.grains.bins))
    cuts = None
    tops = None
    if params.solver.has_interest_area():
        # the domains are sized from the top of each class's (cut) emission
        cuts, gaps, lost = emission_bands(params, met)
        tops = [max(min(params.emission.upper[j], cuts[j]), params.emission.lower[j])
                for j in range(params.grains.bins)]
    dispersal_distance = estimate_dispersal_distance(params, met, tops)

    for j in range(params.grains.bins):

        if np.amax(dispersal_distance[j,:])>1000e3:
            print_warning(f"Grain {j} with diameter {params.grains.diameter[j]} m is expected to disperse for {np.amax(dispersal_distance[j,:])/1000:.0f} km")
        
        xScale[j] = dispersal_distance[j,0] + params.source.radius*3
        yScale[j] = dispersal_distance[j,1] + params.source.radius*3

        if square:
            xScale[j] = np.maximum(xScale[j],yScale[j])
            yScale[j] = xScale[j]

    params.model = ModelParameters()
    params.model.from_params(
        params,
        xScale, yScale
    )
    if cuts is not None:
        params.model.set_emission_cut(np.asarray(cuts, dtype=np.float64))
        params.model.set_emission_gaps(gaps)
        _, where = interest_region(params.solver)
        for j in range(params.grains.bins):
            f = cut_fraction(params, j)
            if f > 0.0:
                bands = ", ".join(f"{a/1e3:.2f}-{b/1e3:.2f}" for a, b in gaps[j] if b > a)
                bands = f" and at {bands} km" if bands else ""
                print_text(f"Grain class {j}: emission above {cuts[j]/1e3:.2f} km{bands} "
                           f"({100*f:.3g}% of its mass) lands {where} and is not modelled")
            if lost[j] > 0.0:
                print_warning(f"Grain class {j}: {100*lost[j]:.3g}% of its mass lands inside, but in thin "
                              f"bands of release heights between others landing outside, and is not modelled")

    return params


def _set_met_interface(params_set, gui=False):
    """Interface to set MetData for AshDisperse.

    The MetData class object stores the meteorological data required for the
    model.
    set_met runs a series of user inputs to initialize the MetData object.
    Additionally, setting meteorological data finalizes the Parameters object
    that stores parameters for the model.

    Args:
        params_set (Parameters): A Parameters object containing parameters for
                                 the model.
        gui (bool, optional): Use a tkinter gui; defaults to False.

    Returns:
        met_set (MetData): A MetData object containing meteorological data.
        params_set (Parameters): An updated Parameters object.

    Raises:
        OSError: If user inputted file not found.
    """
    print_title("Set up meteorological inputs")
    met_source = int(
        query_choices(
            "Source of meteorological data: \n"
            + "   0 -> local netcdf file \n"
            + "   1 -> download ERA5 data \n"
            + "   2 -> standard atmosphere \n"
            + "   3 -> download GFS forecast (about the last two weeks) \n"
            + "   4 -> download GFS archive (2021 onwards) \n",
            choices=["0", "1", "2", "3", "4"],
            default="0",
        )
    )

    if met_source == 0:

        if gui:
            tk.Tk().withdraw()
            met_file = askopenfilename(
                initialdir="./",
                title="Select met file (netCDF)",
                filetypes=(("netCDF", "*.nc"), ("all files", "*.*")),
            )
        else:
            met_file = query_met_file()

        met_nc = _get_local_netcdf_met(met_file)

        met_nc_time = met_nc.validtimes

        if met_nc_time is not None:
            if len(met_nc_time)>1:
                met_datetime = query_datetime(
                   "Date and time for meteorological data (as yyyy-mm-dd hh:mm)."
                   + f"Valid time range is {met_nc_time[0].astype('datetime64[m]')} -- {met_nc_time[-1].astype('datetime64[m]')}"
                )
            elif len(met_nc_time)==1:
                met_datetime = str(met_nc_time[0].astype('datetime64[m]'))
        else:
            raise RuntimeError(f"Met data file {met_file} does not contain recognized time coordinate")

        if met_nc.latitudes is not None:
            if (params_set.source.latitude > met_nc.latitudes.max()) or (params_set.source.latitude < met_nc.latitudes.min()):
                print_warning(f"Source latitude not in extent of Met data {met_file}")
                use_midpoint = query_yes_no("Should I use the mid-point of the latitudes in met data?")
                if use_midpoint:
                    latitude = np.mean(met_nc.latitudes)
                else:
                    print_warning("Incompatible latitude for met data.  Either change source latitude or change met data file.")
                    return None
            else:
                latitude = params_set.source.latitude
        else:
            raise RuntimeError(f"Met data file {met_file} does not contain recognized latitude coordinates")

        if met_nc.longitudes is not None:
            if (params_set.source.longitude > met_nc.longitudes.max()) or (params_set.source.longitude < met_nc.longitudes.min()):
                print_warning(f"Source longitude not in extent of Met data {met_file}")
                use_midpoint = query_yes_no("Should I use the mid-point of the longitudes in met data?")
                if use_midpoint:
                    longitude = np.mean(met_nc.longitudes)
                else:
                    print_warning("Incompatible longitude for met data.  Either change source longitude or change met data file.")
                    return None
            else:
                longitude = params_set.source.longitude
        else:
            raise RuntimeError(f"Met data file {met_file} does not contain recognized longitude coordinates")

        met_set = _extract_local_netcdf_met(met_nc, latitude, longitude, met_datetime)

    elif met_source in (1, 3, 4):
        source, get = {1: ("ecmwf", _get_ecmwf_met), 3: ("gfs", _get_gfs_met),
                       4: ("gfs-archive", _get_gfs_archive)}[met_source]
        met_file = query_change_value(
            "File name for download",
            default=DEFAULT_MET_FILES[source],
            answer_type=str,
        )
        met_datetime = query_datetime(
            "Date and time for meteorological data (as yyyy-mm-dd hh:mm)"
        )
        met_set = get(params_set.source.latitude, params_set.source.longitude,
                      met_datetime, met_filename=met_file)

    elif met_source == 2:
        print("Using Standard Atmosphere")
        met_set = met.MetData()

    return met_set


def _get_local_netcdf_met(met_file, quiet=None):
    if not os.path.isfile(met_file):
        raise OSError("Met file {} does not exist".format(met_file))
    nc_data = NetcdfMet.load(met_file, quiet=quiet)
    return nc_data

def _get_local_netcdf_met_validtimes(nc_data: NetcdfMet) -> np.ndarray[np.datetime64]:
    return nc_data.dataset.valid_time.values


def _extract_local_netcdf_met(nc_data, latitude, longitude, met_datetime):
    profile = nc_data.extract(lat=latitude, lon=longitude, time=met_datetime)
    met_set = met.MetData()
    met_set = met.MetProfile_to_Met(met_set, profile)
    return met_set


def _download_met(cls, label, latitude, longitude, met_datetime, met_filename, quiet=None,
                  **kwargs):
    """Download met data with cls (ERA5, GFSForecast or GFSArchive) around
    (latitude, longitude) at met_datetime to met_filename, and the profile
    there as a MetData labelled label."""
    met_datetime = _as_datetime(met_datetime)
    os.makedirs(os.path.dirname(os.path.abspath(met_filename)), exist_ok=True)
    data = cls(met_filename, quiet=quiet)
    data.download(lat=latitude, lon=longitude, datetime=met_datetime, **kwargs)
    profile = data.extract(lat=latitude, lon=longitude, time=met_datetime)
    return met.MetProfile_to_Met(met.MetData(), profile, source=label)


def _get_ecmwf_met(latitude, longitude, met_datetime, met_filename=DEFAULT_MET_FILES["ecmwf"],
                   quiet=None):
    return _download_met(ERA5, "ERA5", latitude, longitude, met_datetime, met_filename,
                         quiet=quiet)


def _get_gfs_met(latitude, longitude, met_datetime, met_filename=DEFAULT_MET_FILES["gfs"],
                 quiet=None):
    return _download_met(GFSForecast, "GFS forecast", latitude, longitude, met_datetime,
                         met_filename, quiet=quiet)


def _get_gfs_archive(latitude, longitude, met_datetime, met_filename=DEFAULT_MET_FILES["gfs-archive"],
                     cycle=None, quiet=None):
    return _download_met(GFSArchive, "GFS archive", latitude, longitude, met_datetime,
                         met_filename, quiet=quiet, cycle=cycle)


def save_inputs(params, met, filename="AshDisperse"):
    save_parameters(params, file=f"{filename}.params.txt")
    save_met(met, file=f"{filename}.met.npz")


def load_inputs(filename):
    params = load_parameters(f"{filename}.params.txt")
    met = load_met(f"{filename}.met.npz")

    return params, met
    return params, met
