import os
import warnings
from typing import Optional

import numpy as np
import toml

from ..queryreport import is_valid_lat, is_valid_lon
from ..records import optional_record, record
from ..utilities import latlon_point_to_utm_code
from ..warn import warn
from .emission_params import (EmissionParameters,
                              Suzuki_k_from_peak, _emission_dict)
from .grain_params import GrainParameters, _grains_dict
from .met_params import MetParameters
from .model_params import ModelParameters
from .output_params import (OutputParameters,
                            _output_dict)
from .physical_params import (PhysicalParameters, set_Kappa_v,
                              _physical_dict)
from .solver_params import (SolverParameters,
                            _solver_dict)
from .source_params import (SourceParameters,
                            _source_dict)



def _f64(values) -> np.ndarray:
    """values (a list, from a parameter file or the caller) as a float64
    array."""
    return np.asarray(values, dtype=np.float64).ravel()


def _i64(values) -> np.ndarray:
    return np.asarray(values, dtype=np.int64).ravel()


param_spec = {}
param_spec["solver"] = optional_record(SolverParameters)
param_spec["grains"] = optional_record(GrainParameters)
param_spec["emission"] = optional_record(EmissionParameters)
param_spec["source"] = optional_record(SourceParameters)
param_spec["physical"] = optional_record(PhysicalParameters)
param_spec["met"] = optional_record(MetParameters)
param_spec["model"] = optional_record(ModelParameters)
param_spec["output"] = optional_record(OutputParameters)


@record(param_spec)
class Parameters:
    source: SourceParameters | None
    grains: GrainParameters | None
    emission: EmissionParameters | None
    solver: SolverParameters | None
    physical: PhysicalParameters | None
    met: MetParameters | None
    model: ModelParameters | None
    output: OutputParameters | None

    def __init__(self):
        self.source = None
        self.grains = None
        self.emission = None
        self.solver = None
        self.physical = None
        self.met = None
        self.model = None
        self.output = None

    def update(self, with_utm: bool=True):
        if with_utm:
            self.source.utm_from_latlon()
        _ = self.source.validate()
        _ = self.grains.validate()
        _ = self.emission.validate()
        # The source is defined in the plume, 0 <= z <= PlumeHeight: a profile
        # reaching above it would lose the mass emitted there.
        if self.emission.len() != self.grains.bins:
            raise ValueError("In EmissionParameters: need one emission profile per grain class")
        for j in range(self.emission.len()):
            if self.emission.upper[j] > self.source.PlumeHeight * (1.0 + 1e-12):
                raise ValueError(
                    "In EmissionParameters: upper must not exceed the plume height "
                    "(PlumeHeight); lower the emission top or raise PlumeHeight"
                )
        _ = self.solver.validate()
        if self.solver.grain_N_log2.size > 0 and self.solver.grain_N_log2.size != self.grains.bins:
            raise ValueError("solver.grain_N_log2 must have one entry per grain class")
        if self.solver.grain_dom_log2.size > 0 and self.solver.grain_dom_log2.size != self.grains.bins:
            raise ValueError("solver.grain_dom_log2 must have one entry per grain class")
        _ = self.physical.validate()
        _ = self.met.validate()
        _ = self.output.validate()


    def describe(self):
        print("AshDisperse parameters")
        self.source.describe()
        self.grains.describe()
        self.emission.describe()
        self.solver.describe()
        self.physical.describe()
        if self.model is not None:
            self.model.describe()
        # self.met.describe()
        self.output.describe()


# pylint: disable=E1101
Parameters_type = Parameters._numba_type_


def copy_parameters(A):
    new_A = Parameters()
    new_A.source = SourceParameters(
        A.source.latitude,
        A.source.longitude,
        A.source.utmcode,
        A.source.radius,
        A.source.PlumeHeight,
        A.source.MER,
        A.source.duration,
        name=A.source.name,
    )
    new_A.grains = GrainParameters()
    for j in range(A.grains.bins):
        new_A.grains.add_grain(
            A.grains.diameter[j], A.grains.density[j], A.grains.proportion[j]
        )
    new_A.grains.set_settling_speed(A.grains.settling_speed)
    new_A.emission = EmissionParameters()
    for j in range(A.emission.len()):
        new_A.emission.add_profile(
            A.emission.lower[j], A.emission.upper[j], A.emission.profile[j], A.emission.Suzuki_k[j]
        )
    new_A.solver = SolverParameters(
        domX=A.solver.domX,
        domY=A.solver.domY,
        minN_log2=A.solver.minN_log2,
        maxN_log2=A.solver.maxN_log2,
        epsilon=A.solver.epsilon,
        fft_tol=A.solver.fft_tol,
        met_cheb_N=A.solver.met_cheb_N,
        z_top=A.solver.z_top,
        upper_map_factor=A.solver.upper_map_factor,
        element_factor=A.solver.element_factor,
        element_split=A.solver.element_split,
        fft_window=A.solver.fft_window,
        met_fit_tol=A.solver.met_fit_tol,
        element_min_N_log2=A.solver.element_min_N_log2,
        banded=A.solver.banded,
        met_partition=A.solver.met_partition,
        interest_radius=A.solver.interest_radius,
        Nx_log2=A.solver.Nx_log2,
        Ny_log2=A.solver.Ny_log2,
    )
    new_A.solver.set_grain_N_log2(np.array(A.solver.grain_N_log2, dtype=np.int64))
    new_A.solver.set_interest_extent(np.array(A.solver.interest_extent, dtype=np.float64))
    new_A.solver.set_grain_dom_log2(np.array(A.solver.grain_dom_log2, dtype=np.int64))
    new_A.solver.emission_breakpoints = A.solver.emission_breakpoints
    new_A.physical = PhysicalParameters(
        A.physical.Kappa_h, A.physical.Kappa_v, A.physical.g, A.physical.mu
    )
    new_A.physical.set_Kappa_v_profile(A.physical.Kappa_v_z, A.physical.Kappa_v_values)
    new_A.physical.Kappa_v = A.physical.Kappa_v
    new_A.physical.set_Kappa_v_model(
        A.physical.Kappa_v_model, A.physical.blh, A.physical.u_star,
        A.physical.heat_flux, A.physical.mixing_length,
    )
    new_A.physical.set_Kappa_v_model_table(
        A.physical.Kappa_v_model_z, A.physical.Kappa_v_model_values)
    new_A.physical.set_Kappa_v_model_parts(
        A.physical.Kappa_v_model_B, A.physical.Kappa_v_local_z,
        A.physical.Kappa_v_local_values, A.physical.Kappa_v_model_points)
    if A.met is not None:
        new_A.met = MetParameters(A.met.U_scale, A.met.Ws_scale)
    if A.model is not None:
        new_A.model = ModelParameters()
        new_A.model.from_lists(
            A.model.SettlingScale,
            A.model.Velocity_ratio,
            A.model.xScale,
            A.model.yScale,
            A.model.Lx,
            A.model.Ly,
            A.model.cScale,
            A.model.QScale,
            A.model.Peclet_number,
            A.model.Diffusion_ratio,
            A.model.sigma_hat,
            A.model.sigma_hat_scale,
        )
        new_A.model.set_emission_cut(np.array(A.model.emission_cut, dtype=np.float64))
        new_A.model.set_emission_gaps(np.array(A.model.emission_gaps, dtype=np.float64))
    new_A.output = OutputParameters(A.output.start, A.output.stop, A.output.step)
    return new_A


def update_parameters(
    A,
    *args,
    name=None,
    domX=None,
    domY=None,
    minN_log2=None,
    maxN_log2=None,
    epsilon=None,
    fft_tol=None,
    met_cheb_N=None,
    z_top=None,
    upper_map_factor=None,
    element_factor=None,
    grain_N_log2=None,
    Nx_log2=None,
    Ny_log2=None,
    grains=None,
    emissions: Optional[ list[dict[str,int | float]] | str ] = None,
    latitude=None,
    longitude=None,
    radius=None,
    PlumeHeight=None,
    MER=None,
    duration=None,
    Kappa_h=None,
    Kappa_v=None,
    g=None,
    mu=None,
    start=None,
    stop=None,
    step=None,
    met_fit_tol=None,
    fft_window=None,
    interest_radius=None,
    interest_extent=None,
    Kappa_v_z=None,
    Kappa_v_model=None,
    blh=None,
    u_star=None,
    heat_flux=None,
    mixing_length=None,
    banded=None,
    met_partition=None,
    element_min_N_log2=None,
    element_split=None,
    grain_dom_log2=None,
):
    """Change the parameters A in place, and return them.

    Every key of the [source], [solver], [physical] and [output] sections of
    a parameter file can be given by its name (all by keyword), except
    utmcode, which follows from latitude and longitude.  The grain classes
    and their emission profiles are changed together: grains, a list of
    dicts with the keys class, diameter, density, proportion (and
    settling_speed for all or none), and emissions, a list of dicts with
    the keys class, lower, upper and Suzuki_k or Suzuki_peak (and profile),
    or "single" to give every class the first class's profile.  Kappa_v_z
    needs Kappa_v.  start, stop and step NaN: no output heights.
    """

    # every setting is by keyword; update_parameters(A, Met, ...) was the
    # old form (the met data are no longer used here: solve applies them)
    if args:
        from ..met.met import MetData
        if len(args) == 1 and isinstance(args[0], MetData):
            warnings.warn("update_parameters no longer takes the met data: "
                          "call update_parameters(params, ...) without it.",
                          DeprecationWarning, stacklevel=2)
        else:
            raise TypeError("update_parameters takes the parameters and then keyword "
                            f"arguments only ({len(args)} more positional given)")
    if name is not None and not isinstance(name, str):
        raise TypeError(f"update_parameters: name must be a str, not {type(name).__name__}")

    # solver
    if domX is not None:
        A.solver.domX = domX
    if domY is not None:
        A.solver.domY = domY
    if minN_log2 is not None:
        A.solver.minN_log2 = minN_log2
    if maxN_log2 is not None:
        A.solver.maxN_log2 = maxN_log2
    if epsilon is not None:
        A.solver.epsilon = epsilon
    if fft_tol is not None:
        A.solver.fft_tol = fft_tol
    if met_cheb_N is not None:
        A.solver.met_cheb_N = met_cheb_N
    if z_top is not None:
        A.solver.z_top = z_top
    if upper_map_factor is not None:
        _warn_upper_map_factor(upper_map_factor, "update_parameters")
        A.solver.upper_map_factor = upper_map_factor
    if met_fit_tol is not None:
        A.solver.met_fit_tol = float(met_fit_tol)
    if banded is not None:
        A.solver.banded = bool(banded)
    if met_partition is not None:
        A.solver.met_partition = str(met_partition)
    if fft_window is not None:
        A.solver.fft_window = int(fft_window)
    if interest_radius is not None:
        A.solver.interest_radius = float(interest_radius)
    if interest_extent is not None:
        A.solver.set_interest_extent(np.array(interest_extent, dtype=np.float64).ravel())
    if Kappa_v_z is not None and Kappa_v is None:
        raise ValueError("Kappa_v_z needs Kappa_v (the values at those heights)")
    if Kappa_v_model is not None:
        A.physical.Kappa_v_model = str(Kappa_v_model)
        A.physical.clear_Kappa_v_model_table()
    if blh is not None:
        A.physical.blh = np.float64(blh)
    if u_star is not None:
        A.physical.u_star = np.float64(u_star)
    if heat_flux is not None:
        A.physical.heat_flux = np.float64(heat_flux)
    if mixing_length is not None:
        A.physical.mixing_length = np.float64(mixing_length)
    if element_factor is not None:
        A.solver.element_factor = element_factor
    if element_min_N_log2 is not None:
        A.solver.element_min_N_log2 = int(element_min_N_log2)
    if element_split is not None:
        A.solver.element_split = float(element_split)
    if grain_dom_log2 is not None:
        A.solver.set_grain_dom_log2(np.array(grain_dom_log2, dtype=np.int64).ravel())
    if grain_N_log2 is not None:
        A.solver.set_grain_N_log2(np.array(grain_N_log2, dtype=np.int64))
    if Nx_log2 is not None:
        A.solver.Nx_log2 = Nx_log2
    if Ny_log2 is not None:
        A.solver.Ny_log2 = Ny_log2

    # grains
    if grains is not None:
        if not isinstance(grains, list):
            raise ValueError(
                "in update_parameters, grains must be a list of dicts; "
                + "received {}".format(grains)
            )
        if not all(
            "class" in g and "diameter" in g and "density" in g and "proportion" in g
            for g in grains
        ):
            raise ValueError(
                "in update parameters, grains must be a list of dicts with "
                + "dict containing the keys 'class', 'diameter', 'density',"
                + " 'proportion'; received {}".format(grains)
            )
        grains = sorted(grains, key=lambda p: p["class"], reverse=False)
        diameter = [g['diameter'] for g in grains]
        density = [g['density'] for g in grains]
        proportion = [g['proportion'] for g in grains]
        A.grains.from_lists(_f64(diameter), _f64(density), _f64(proportion))
        # optional 'settling_speed' (m/s, constant in height): all classes or none
        given = ["settling_speed" in g for g in grains]
        if any(given) and not all(given):
            raise ValueError("in update parameters, give settling_speed for every grain class or none")
        if all(given):
            A.grains.set_settling_speed(np.array([g["settling_speed"] for g in grains], dtype=np.float64))
        A.grains.validate()

    if emissions is not None:
        if isinstance(emissions, list):
            if not all(
                "class" in g and "lower" in g and "upper" in g and ("Suzuki_k" in g or "Suzuki_peak" in g)
                for g in emissions
            ):
                raise ValueError(
                    "in update parameters, emissions must be a list of dicts with "
                    + "dict containing the keys 'class', 'lower', 'upper',"
                    + f" and either 'Suzuki_k' or 'Suzuki_peak'; received {emissions}"
                )
            emissions = sorted(emissions, key=lambda p: p["class"], reverse=False)
            profile_list = []
            lower_list = []
            upper_list = []
            Suzuki_k_list = []
            for this_emission in emissions:
                profile = this_emission.get("profile", 0)   # 0: Suzuki, 1: uniform
                lower = this_emission["lower"]
                upper = this_emission["upper"]
                if "Suzuki_peak" in this_emission:
                    Suzuki_k = Suzuki_k_from_peak(this_emission["Suzuki_peak"],lower,upper)
                else:
                    Suzuki_k = this_emission["Suzuki_k"]
                profile_list.append(profile)
                lower_list.append(lower)
                upper_list.append(upper)
                Suzuki_k_list.append(Suzuki_k)
            
            A.emission.from_lists(_f64(lower_list), _f64(upper_list), _i64(profile_list), _f64(Suzuki_k_list))
        elif isinstance(emissions, str):
            if emissions == 'single':
                profile_list = [A.emission.profile[0] for _ in range(A.grains.bins)]
                lower_list = [A.emission.lower[0] for _ in range(A.grains.bins)]
                upper_list = [A.emission.upper[0] for _ in range(A.grains.bins)]
                Suzuki_k_list = [A.emission.Suzuki_k[0] for _ in range(A.grains.bins)]

                A.emission.from_lists(_f64(lower_list), _f64(upper_list), _i64(profile_list),
                                      _f64(Suzuki_k_list))
            else:
                raise ValueError("in update_parameters, emissions must be a list of dicts or the string 'single'; "
                    + f"received {emissions}")

        else:
            raise ValueError(
                "in update_parameters, emissions must be a list of dicts or the string 'single'; "
                + f"received {emissions}"
            )
    
    if not (grains is not None) == (emissions is not None):
        raise ValueError("Need to update both grains and emissions")

    # source
    if name is not None:
        A.source.name = name
    if latitude is not None:
        if is_valid_lat(latitude):
            A.source.latitude = np.float64(latitude)
        else:
            raise ValueError(
                "In update_parameters, latitude must be a valid latitude in "
                + " decimal degrees"
            )
    if longitude is not None:
        if is_valid_lon(longitude):
            A.source.longitude = np.float64(longitude)
        else:
            raise ValueError(
                "In update_parameters, latitude must be a valid longitude in "
                + " decimal degrees"
            )
    if (latitude is not None) or (longitude is not None):
        A.source.utmcode = latlon_point_to_utm_code(
            A.source.latitude, A.source.longitude
        )

    if radius is not None:
        if radius < 0:
            raise ValueError("In update_parameters, radius must be positive")
        A.source.radius = np.float64(radius)

    if PlumeHeight is not None:
        if PlumeHeight < 0:
            raise ValueError("In update_parameters, PlumeHeight must be positive")
        # emission up to the plume top stays up to the plume top (unless the
        # emissions are given in this call)
        if not isinstance(emissions, list):
            H = A.source.PlumeHeight
            for j in range(A.emission.len()):
                if abs(A.emission.upper[j] - H) <= 1e-12 * H:
                    A.emission.upper[j] = float(PlumeHeight)
        A.source.PlumeHeight = np.float64(PlumeHeight)

    if MER is not None:
        if MER < 0:
            raise ValueError("In update_parameters, MER must be positive")
        A.source.MER = np.float64(MER)

    if duration is not None:
        if duration < 0:
            raise ValueError("In update_parameters, duration must be positive")
        A.source.duration = np.float64(duration)

    # physical
    if Kappa_h is not None:
        if Kappa_h < 0:
            raise ValueError("In PhysicalParameters, Kappa_h must be positive")
        A.physical.Kappa_h = np.float64(Kappa_h)

    if Kappa_v is not None:
        # a number (constant) or values at the heights Kappa_v_z
        set_Kappa_v(A.physical, Kappa_v, Kappa_v_z)

    if g is not None:
        if g <= 0:
            raise ValueError("In PhysicalParameters, g must be positive")
        A.physical.g = np.float64(g)

    if mu is not None:
        if mu <= 0:
            raise ValueError("In PhysicalParameters, mu must be positive")
        A.physical.mu = np.float64(mu)

    # wind_speed = met.max_wind_speed(A.source.PlumeHeight)
    # ws = met.settling_speed_value(A, 0.0)
    # A.met = MetParameters(wind_speed, ws)

    # A.model.from_params(A.solver, A.met, A.source, A.grains, A.physical)

    A.output.set(start, stop, step)

    return A


def save_parameters(params, file="parameters.toml"):
    if os.path.exists(file):
        print(
            "WARNING: {outname} already exists and will be replaced".format(
                outname=file
            )
        )

    pdict = {
        "source": _source_dict(params.source),
        "grains": _grains_dict(params.grains),
        "emission": _emission_dict(params.emission),
        "solver": _solver_dict(params.solver),
        "physical": _physical_dict(params.physical),
    }
    if params.output.Nz > 0:
        pdict["output"] = _output_dict(params.output)
    
    with open(file, "w") as f:
        toml.dump(pdict,f)


def read_parameter_file(file) -> dict:
    """The sections of a parameter file, as a dictionary; warns about those,
    and their keys, that are not read."""
    if not os.path.exists(file):
        raise IOError("AshDisperse parameters file {} not found".format(file))

    try:
        with open(file, 'r') as f:
            paramset = toml.load(f)
    except:
        raise RuntimeError(f'Unable to read file {file}')

    _check_keys(paramset, file)
    return paramset


def load_parameters(file):
    """Parameters from a parameter file (TOML).  Its [met], [run] and
    [[ensemble]] sections are not used: see run."""
    return parameters_from_file(read_parameter_file(file), file)


def parameters_from_file(paramset: dict, file) -> Parameters:
    """Parameters from the sections of a file (read_parameter_file)."""
    params = parameters_from_dict(paramset)
    _warn_utmcode(params.source, file)

    # windSpeed = met.max_wind_speed(params.source.PlumeHeight)
    # ws = met.settling_speed(params, np.atleast_1d(0.0))[0]
    # params.met = MetParameters(windSpeed, ws)

    # params.model = ModelParameters()
    # params.model.from_params(params.solver,
    #                          params.met,
    #                          params.source,
    #                          params.grains,
    #                          params.physical)

    return params

_SOLVER_KEYS = {
    "domX": float, "domY": float, "minN_log2": int, "maxN_log2": int,
    "Nx_log2": int, "Ny_log2": int, "epsilon": float, "fft_tol": float,
    "met_cheb_N": int, "z_top": float, "upper_map_factor": float,
    "element_factor": float, "fft_window": int, "met_fit_tol": float,
    "element_min_N_log2": int, "interest_radius": float, "element_split": float,
    "banded": bool, "met_partition": str,
}

# The keys of each section of a parameter file that this package reads
# (save_parameters writes them; [grains] bins is written and not read).
_FILE_KEYS = {
    "source": {"name", "latitude", "longitude", "utmcode", "radius", "PlumeHeight", "MER",
               "duration"},
    "grains": {"bins", "diameter", "density", "proportion", "settling_speed"},
    "emission": {"lower", "upper", "profile", "Suzuki_k"},
    "solver": set(_SOLVER_KEYS) | {"interest_extent", "grain_N_log2", "grain_dom_log2"},
    "physical": {"Kappa_h", "Kappa_v", "Kappa_v_z", "g", "mu", "Kappa_v_model", "blh", "u_star",
                 "heat_flux", "mixing_length"},
    "output": {"start", "stop", "step"},
    # used by run, and by the Fortran code
    "met": {"source", "file", "datetime", "latitude", "longitude", "surface_file"},
    "run": {"threads", "output", "physical_output", "levels", "met_profile_output", "xScale", "yScale",
            "raster_output", "raster_resolution", "raster_extent", "gpu", "min_load", "load_error",
            "contour_tol", "contour_tol_rel", "max_N_log2", "max_memory_GB"},
    "ensemble": {"MER", "duration", "proportion", "lower", "upper", "profile", "Suzuki_k"},
}
# Options that have been removed: ignored without a warning, so that older
# files still read.
_REMOVED_KEYS = {"solver": {"plateau_factor", "upper_map", "emission_breakpoints", "met_elements",
                            "h_refine", "h_refine_N_log2"}}


def _warn_upper_map_factor(value, where: str) -> None:
    """upper_map_factor is no longer used: warn if it is set to anything but
    its old default."""
    if float(value) != 10.0:
        warn(f"{where}: upper_map_factor is no longer used and is ignored (the region "
             "above the plume top is solved on elements with a decay condition at "
             "their top)")


def _warn_utmcode(source: SourceParameters, file) -> None:
    """The UTM zone is always the vent's (Parameters.update, and the Fortran
    code): warn if a parameter file gives another."""
    given = int(source.utmcode)
    source.utm_from_latlon()
    if given not in (0, source.utmcode):
        warn(f"{file}: [source] utmcode = {given} is ignored: the UTM zone is always that "
             f"of the vent, {source.utmcode}")


def _check_keys(paramset: dict, file) -> None:
    """Warn about the sections and keys of a parameter file that neither this
    package nor the Fortran code reads: a misspelt key would otherwise take
    its default without a word.  Removed options are ignored silently."""
    sections = []                 # (name, its key in _FILE_KEYS, entries)
    for section, d in paramset.items():
        if section == "ensemble" and isinstance(d, list):
            sections += [(f"ensemble[{q}]", section, t) for q, t in enumerate(d, start=1)]
        else:
            sections.append((section, section, d))
    for label, section, d in sections:
        if section not in _FILE_KEYS or not isinstance(d, dict):
            warn(f"{file}: [{label}] is not a section of an AshDisperse parameter "
                 "file and is ignored")
            continue
        known = _FILE_KEYS[section] | _REMOVED_KEYS.get(section, set())
        unknown = [k for k in d if k not in known]
        if unknown:
            warn(f"{file}: [{label}] {', '.join(unknown)}: not "
                 f"{'a parameter' if len(unknown) == 1 else 'parameters'} of AshDisperse, "
                 "ignored (see the parameter table in the docs)")
    if "upper_map_factor" in paramset.get("solver", {}):
        _warn_upper_map_factor(paramset["solver"]["upper_map_factor"], str(file))


def _given(d: dict, keys: dict) -> dict:
    """The entries of d named in keys, converted; missing keys are left to
    the constructor's defaults (the same as the Fortran code's)."""
    return {k: conv(d[k]) for k, conv in keys.items() if k in d}


def solver_from_dict(d: dict) -> SolverParameters:
    """SolverParameters from a [solver] dictionary (as written by save_parameters).

    Missing keys take the SolverParameters defaults.  Keys of options that
    have been removed (plateau_factor, upper_map, emission_breakpoints,
    met_elements, h_refine, h_refine_N_log2) are ignored.  upper_map_factor
    is read but no longer used (load_parameters warns if it is not 10)."""
    solver = SolverParameters(**_given(d, _SOLVER_KEYS))

    ie = d.get("interest_extent", [])
    if len(ie) > 0:
        solver.set_interest_extent(np.array(ie, dtype=np.float64))
    gn = d.get("grain_N_log2", [])
    if len(gn) > 0:
        solver.set_grain_N_log2(np.array(gn, dtype=np.int64))
    gd = d.get("grain_dom_log2", [])
    if len(gd) > 0:
        solver.set_grain_dom_log2(np.array(gd, dtype=np.int64))
    return solver


def parameters_from_dict(paramset: dict) -> Parameters:
    """Parameters from a parameter-file dictionary.

    [source] latitude and longitude, and [grains] and [emission] (diameter,
    density, proportion; lower, upper, Suzuki_k), are required.  Every other
    key, and the [solver], [physical] and [output] sections, may be left out
    and then take the defaults of the parameter classes, which are those of
    the Fortran code: radius 10 km, PlumeHeight 10 km, MER 1e6 kg/s,
    duration 18000 s, utmcode 0, profile 0 (Suzuki), Kappa_h 100 m^2/s,
    Kappa_v 10 m^2/s, g 9.81 m/s^2, mu 1.85e-5 Pa s, no output heights (a
    section with some of start, stop and step: 0, 40 km and 1 km for the
    others), and the SolverParameters defaults."""

    params = Parameters()

    src = paramset.get("source", {})
    for key in ("latitude", "longitude"):
        if key not in src:
            raise ValueError(f"[source] {key} is required")
    params.source = SourceParameters(**_given(src, {
        "latitude": float, "longitude": float, "utmcode": int, "radius": float,
        "PlumeHeight": float, "MER": float, "duration": float, "name": str}))

    params.grains = GrainParameters()
    g = paramset["grains"]
    params.grains.from_lists(_f64(g["diameter"]), _f64(g["density"]), _f64(g["proportion"]))
    params.grains.set_settling_speed(
        np.array(paramset["grains"].get("settling_speed", []), dtype=np.float64))
    
    params.emission = EmissionParameters()
    e = paramset["emission"]
    # older files have no profile: 0 (Suzuki) for every class
    profile = e["profile"] if "profile" in e else [0] * len(e["upper"])
    params.emission.from_lists(_f64(e["lower"]), _f64(e["upper"]), _i64(profile), _f64(e["Suzuki_k"]))

    params.solver = solver_from_dict(paramset.get("solver", {}))

    phys = paramset.get("physical", {})
    params.physical = PhysicalParameters(**_given(phys, {"Kappa_h": float, "g": float, "mu": float}))
    if "Kappa_v" in phys:
        set_Kappa_v(params.physical, phys["Kappa_v"], phys.get("Kappa_v_z"))
    elif "Kappa_v_z" in phys:
        raise ValueError("[physical] Kappa_v_z needs Kappa_v (the values at those heights)")
    model = PhysicalParameters()   # the Kappa_v_model defaults
    params.physical.set_Kappa_v_model(
        str(phys.get("Kappa_v_model", model.Kappa_v_model)),
        float(phys.get("blh", model.blh)),
        float(phys.get("u_star", model.u_star)),
        float(phys.get("heat_flux", model.heat_flux)),
        float(phys.get("mixing_length", model.mixing_length)),
    )

    params.output = OutputParameters(**_given(paramset.get("output", {}),
                                              {"start": float, "stop": float, "step": float}))

    return params

