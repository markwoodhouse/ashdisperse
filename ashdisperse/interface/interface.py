# -*- coding: utf-8 -*-
import contextlib
import contextvars
import datetime
import os
import tkinter as tk
from tkinter.filedialog import askopenfilename

import numpy as np

from ..met import ERA5, GFSArchive, GFSForecast, NetcdfMet, load_met, met, save_met
from ..met.met_netcdf import dataset_lon
from ..params import (EmissionParameters, GrainParameters, MetParameters,
                      ModelParameters, OutputParameters, Parameters,
                      PhysicalParameters, SolverParameters, SourceParameters,
                      Suzuki_k_from_peak, Suzuki_peak_from_k, load_parameters,
                      save_parameters, set_Kappa_v)
from ..queryreport import (print_text, print_title, print_warning,
                           query_change_value, query_choices, query_datetime,
                           query_latlon, query_met_file, query_set_value,
                           query_yes_no)
from ..interest import (INTEREST_MARGIN, cut_fraction, emission_bands,
                        estimate_dispersal_distance)
from ..utilities import latlon_point_to_utm_code, string_to_datetime
from ..utilities.labels import class_labels, classes_label, diameter_label, diameter_range, km, percent

# The messages about the emission that the area of interest cuts out, and
# about classes that travel far (set_model_parameters, at every solve): None
# prints each one; inside report_cuts_once, (quiet, the messages printed so
# far, detail).
_cut_reports = contextvars.ContextVar("cut_reports", default=None)


@contextlib.contextmanager
def report_cuts_once(quiet: bool = False, detail: bool = False):
    """Print each message about the emission that the area of interest cuts
    out once inside this, however many solves there are (resolve_load's
    refinements, the members of an ensemble); with quiet, leave out the
    information and print only the warnings, once; with detail, also each
    class's.  Nested, the outer's messages count and either's quiet and
    detail hold."""
    outer = _cut_reports.get()
    state = ((quiet, set(), detail) if outer is None
             else (outer[0] or quiet, outer[1], outer[2] or detail))
    token = _cut_reports.set(state)
    try:
        yield
    finally:
        _cut_reports.reset(token)


def _report_cut(text: str, warning: bool = False, detail: bool = False) -> None:
    """Print text (a warning, or with detail only in report_cuts_once(detail=True))."""
    state = _cut_reports.get()
    if detail and (state is None or not state[2]):
        return
    if state is not None:
        quiet, seen, _ = state
        if text in seen or (quiet and not warning):
            return
        seen.add(text)
    (print_warning if warning else print_text)(text)


def _area_words(solver) -> tuple[str, str]:
    """The area of interest, and where the ash that is not modelled lands,
    in words (interest.interest_region)."""
    if solver.interest_extent.size == 4:
        x0, x1, y0, y1 = (float(e) for e in solver.interest_extent)
        far = max(np.hypot(x, y) for x in (x0, x1) for y in (y0, y1))
        m = (INTEREST_MARGIN - 1.0) * far
        return (f"the box {x0/1e3:g} to {x1/1e3:g} km east and {y0/1e3:g} to {y1/1e3:g} km north "
                f"of the vent", f"more than {km(m)} outside it")
    r = float(solver.interest_radius)
    return f"within {km(r)} of the vent", f"more than {km(INTEREST_MARGIN * r)} away"


def _report_far(params, distance) -> None:
    """One line on the modelled classes whose ash travels over 1,000 km (why
    it matters: the docs, method.md); a class the area of interest leaves out
    entirely is not modelled, however far it would travel."""
    distance = np.asarray(distance, dtype=float)
    far = [j for j in range(params.grains.bins)
           if distance[j] > 1000e3 and cut_fraction(params, j) < 1.0]
    if not far:
        return
    d = np.asarray(params.grains.diameter, dtype=float)[far]
    sizes = (diameter_label(d[0]) if len(far) == 1 else
             f"{diameter_range(d.min(), d.max())}" if len(far) > 2 else
             f"{diameter_range(d.min(), d.max()).replace(' to ', ' and ')}")
    n = "1 class" if len(far) == 1 else f"{len(far)} classes"
    verb = "travels" if len(far) == 1 else "travel"
    _report_cut(f"{n} ({sizes}) {verb} more than 1,000 km (up to about {km(max(distance[far]))}).")


def _report_cuts(params, cuts, gaps, lost) -> None:
    """The emission that the area of interest leaves out: one line for all
    the classes (each class's with detail)."""
    labels = class_labels(params.grains.diameter)
    d = params.grains.diameter
    area, outside = _area_words(params.solver)
    f = np.array([cut_fraction(params, j) for j in range(params.grains.bins)])
    prop = np.asarray(params.grains.proportion, dtype=float)
    cut = [j for j in range(params.grains.bins) if f[j] > 0.0]
    if cut:
        total = 100 * float(prop @ f) / float(prop.sum())
        _report_cut(f"Area of interest: {area}. {percent(total)} of the erupted mass lands {outside} "
                    f"and is not modelled ({classes_label(labels, d, cut)}).")
    else:
        _report_cut(f"Area of interest: {area}. All the erupted mass is modelled.")
    for j in cut:
        bands = ", ".join(f"{a/1e3:.2f}-{b/1e3:.2f}" for a, b in gaps[j] if b > a)
        bands = f" and at {bands} km" if bands else ""
        _report_cut(f"  {labels[j]}: emission above {cuts[j]/1e3:.2f} km{bands} "
                    f"({percent(100 * f[j])} of its mass)", detail=True)
    thin = [j for j in range(params.grains.bins) if lost[j] > 0.0]
    if thin:
        total = 100 * float(prop @ np.asarray(lost, dtype=float)) / float(prop.sum())
        _report_cut(f"{percent(total)} of the erupted mass ({classes_label(labels, d, thin)}) lands inside "
                    "the area of interest but is released in thin bands between heights whose ash "
                    "lands outside, and is not modelled.", warning=True)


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


def print_output_parameters(output_params):
    print_title("Output parameters for AshDisperse")
    if output_params.Nz == 0:
        print_text("  Altitudes: none (the ground only)")
    else:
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
    print_text("  Vertical solver: {} (banded = {}), met_partition = {}".format(
        "banded" if solver_params.banded else "collocation", bool(solver_params.banded),
        solver_params.met_partition))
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
    from ..containers.velocities import DENSE_FIT_TOL, MET_FIT_EPS_FACTOR
    if solver_params.met_fit_tol == 0:
        print_text(
            "  Met profile fit tolerance, met_fit_tol = 0 (automatic: {:g} epsilon = {:g}, "
            "at least {:g} for a dense profile)".format(
                MET_FIT_EPS_FACTOR, MET_FIT_EPS_FACTOR * solver_params.epsilon, DENSE_FIT_TOL
            )
        )
    else:
        print_text(
            "  Met profile fit tolerance, met_fit_tol = {}".format(solver_params.met_fit_tol)
        )
    print_text(
        "  Met profiles held constant above z_top = {} m".format(solver_params.z_top)
    )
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
    o = params_set.output
    if o is None or o.Nz == 0:      # (up to a tenth above the plume top)
        top = 1.1 * params_set.source.PlumeHeight
        o = OutputParameters(start=0, stop=top, step=top / 10)
    params_set.output = OutputParameters(
        start=query_change_value("  Lower altitude", default=o.start, answer_type=float),
        stop=query_change_value("  Upper altitude", default=o.stop, answer_type=float),
        step=query_change_value("  Altitude step", default=o.step, answer_type=float),
    )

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
    params_set.output = OutputParameters()
    if query_yes_no("Keep concentrations at heights above the ground?", default="no"):
        params_set = set_output_parameters(params_set)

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
        _report_cuts(params, cuts, gaps, lost)
    _report_far(params, np.amax(dispersal_distance, axis=1))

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
            # the file's longitudes may be 0..360 (the downloads of this package) or -180..180
            source_lon = dataset_lon(met_nc.longitudes, params_set.source.longitude)
            if (source_lon > met_nc.longitudes.max()) or (source_lon < met_nc.longitudes.min()):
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
        print("Using the standard atmosphere, with a wind that is uniform in height")
        speed = 0.0
        while not speed > 0.0:      # the solver scales by the wind speed
            speed = query_set_value("  Wind speed (m/s), more than 0", answer_type=float, lower=0.0)
        towards = query_set_value("  Direction the wind blows towards (degrees clockwise from north)",
                                  answer_type=float, lower=-360.0, upper=360.0)
        u = speed * np.sin(np.radians(towards))
        v = speed * np.cos(np.radians(towards))
        met_set = met.MetData()
        met_set.set_zuv_data(np.array([0.0, 50e3]), np.full(2, u), np.full(2, v))

    return met_set


def _get_local_netcdf_met(met_file, quiet=None):
    if not os.path.isfile(met_file):
        raise OSError("Met file {} does not exist".format(met_file))
    nc_data = NetcdfMet.load(met_file, quiet=quiet)
    return nc_data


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
