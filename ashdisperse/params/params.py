import difflib
import os
import textwrap

import numpy as np
import toml

from ..records import optional_record, record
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


def per_class(value, n: int, where: str, number: bool = True) -> list:
    """value as a list of one value per grain class (n of them): a number
    (if number) is the value of every class, and a list must have n
    values.  where names the key in the messages."""
    if np.ndim(value) == 0:
        if not number:
            raise ValueError(f"{where} needs one value per grain class, a list of {n}")
        return [value] * n
    values = list(np.ravel(value))
    if len(values) != n:
        raise ValueError(f"{where} has {len(values)} values for {n} grain classes: give one "
                         "value per class, or a number for all of them")
    return values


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
        self.check(with_utm)
        _ = self.met.validate()

    def check(self, with_utm: bool=True):
        """The checks of update, without the met data (which the solve
        sets)."""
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
            "contour_tol", "contour_tol_rel", "max_N_log2", "max_memory_GB", "detail"},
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


def update_parameters(A, **changes):
    """Change the parameters A in place, and return them.

    Every key of the [source], [emission], [solver], [physical] and
    [output] sections of a parameter file can be given by its name, by
    keyword (the list below), except utmcode, which follows from latitude
    and longitude.  A key given as None is left as it is.  As in a file,
    lower, upper, profile and Suzuki_k are each a number, the same for
    every grain class, or a list of one value per class.  The changes are read as a parameter file is,
    with the same conversions and checks, and the whole set is then
    checked: a change that leaves it inconsistent fails here, and leaves A
    as it was.

    - PlumeHeight also moves the top of any emission profile that reaches
      the plume top (unless emissions are given as a list or a dict, or
      upper is given).
    - Kappa_v alone is a constant; with Kappa_v_z, the values at those
      heights.  Kappa_v_z needs Kappa_v.
    - start, stop and step: those not given keep their values, or take the
      defaults (0, 40 km and 1 km) if there were no heights; all three NaN:
      no output heights.
    - grains, a list of dicts with the keys class, diameter, density,
      proportion (and settling_speed for all or none), changes the grain
      classes; their emission is then given too, by emissions or the keys
      of [emission] (a key not given keeps its value if it is the same for
      every class).
    - emissions, the emission profiles: a dict with the keys lower, upper
      and Suzuki_k or Suzuki_peak (and profile), one profile for every
      class; a list of such dicts, each with the key class, one for each
      class; or "single" to give every class the first class's profile.
    """
    changes = {k: v for k, v in changes.items() if v is not None}
    _check_update_keys(changes)
    if "name" in changes and not isinstance(changes["name"], str):
        raise TypeError(f"update_parameters: name must be a str, not {type(changes['name']).__name__}")
    if "Kappa_v_z" in changes and "Kappa_v" not in changes:
        raise ValueError("Kappa_v_z needs Kappa_v (the values at those heights)")
    grains, emissions = changes.pop("grains", None), changes.pop("emissions", None)
    if grains is not None and emissions is None and not any(_SECTION_OF[k] == "emission"
                                                             for k in changes):
        raise ValueError("update_parameters: new grains need their emission too (emissions, "
                         "or the keys lower, upper, profile and Suzuki_k)")
    if "upper_map_factor" in changes:
        _warn_upper_map_factor(changes["upper_map_factor"], "update_parameters")

    d = _parameter_dict(A)
    d.setdefault("output", {})
    # kept while the model is "none", so that a later model has them
    d["physical"].update({k: getattr(A.physical, k) for k in _KAPPA_V_MODEL_KEYS})
    changed = {_SECTION_OF[k] for k in changes}

    if grains is not None:
        d["grains"] = _grains_section(grains)
        changed.add("grains")
        if emissions is None:
            # the emission keys not given keep their value if it is the same
            # for every class (the others must be given)
            for k in _FILE_KEYS["emission"] - set(changes):
                values = d["emission"].get(k, [0])
                if len(set(values)) == 1:
                    d["emission"][k] = values[0]
    if emissions is not None:
        d["emission"] = _emission_section(emissions, d["emission"], len(d["grains"]["diameter"]))
        changed.add("emission")
    if "PlumeHeight" in changes and not isinstance(emissions, (list, dict)) and "upper" not in changes:
        # emission up to the plume top stays up to the plume top
        H = float(A.source.PlumeHeight)
        d["emission"]["upper"] = [float(changes["PlumeHeight"]) if abs(u - H) <= 1e-12 * H else u
                                  for u in d["emission"]["upper"]]
        changed.add("emission")
    if "Kappa_v" in changes and "Kappa_v_z" not in changes:
        d["physical"].pop("Kappa_v_z", None)
    heights = {k: changes.pop(k) for k in ("start", "stop", "step") if k in changes}
    if heights:
        output = OutputParameters(**d["output"])
        output.set(**heights)
        d["output"] = _output_dict(output)
    for k, v in changes.items():
        d[_SECTION_OF[k]][k] = v

    new = parameters_from_dict(d)
    new.solver.emission_breakpoints = A.solver.emission_breakpoints
    new.check()
    # the sections that did not change keep what a solve added to them
    for section in changed:
        setattr(A, section, getattr(new, section))
    return A


# the keyword of update_parameters -> its section of a parameter file
_UPDATE_SECTIONS = ("source", "emission", "solver", "physical", "output")
_SECTION_OF = {k: s for s in _UPDATE_SECTIONS for k in _FILE_KEYS[s] - {"utmcode"}}
_UPDATE_KEYS = set(_SECTION_OF) | {"grains", "emissions"}
_KAPPA_V_MODEL_KEYS = ("Kappa_v_model", "blh", "u_star", "heat_flux", "mixing_length")

update_parameters.__doc__ += "\n    The keys, by section:\n\n" + "".join(
    textwrap.fill(", ".join(sorted(k for k in _SECTION_OF if _SECTION_OF[k] == s)), 76,
                  initial_indent=f"    - [{s}] ", subsequent_indent="      ",
                  break_on_hyphens=False) + "\n"
    for s in _UPDATE_SECTIONS) + "    - grains, emissions (above)\n"


def _check_update_keys(changes: dict) -> None:
    for k in changes:
        if k in _UPDATE_KEYS:
            continue
        message = f"update_parameters() got an unexpected keyword argument '{k}'"
        if k == "utmcode":
            message += ": utmcode follows from latitude and longitude"
        else:
            close = difflib.get_close_matches(k, sorted(_UPDATE_KEYS), n=1)
            if close:
                message += f"; did you mean '{close[0]}'?"
        raise TypeError(message)


def _grains_section(grains) -> dict:
    """The [grains] section from update_parameters' grains (a list of dicts)."""
    if not isinstance(grains, list):
        raise ValueError(f"in update_parameters, grains must be a list of dicts; received {grains}")
    if not all(isinstance(g, dict) and {"class", "diameter", "density", "proportion"} <= set(g)
               for g in grains):
        raise ValueError(
            "in update_parameters, grains must be a list of dicts with the keys 'class', "
            f"'diameter', 'density' and 'proportion'; received {grains}")
    grains = sorted(grains, key=lambda g: g["class"])
    section = {k: [g[k] for g in grains] for k in ("diameter", "density", "proportion")}
    # optional settling_speed (m/s, constant in height): all classes or none
    given = ["settling_speed" in g for g in grains]
    if any(given) and not all(given):
        raise ValueError("in update_parameters, give settling_speed for every grain class or none")
    if all(given):
        section["settling_speed"] = [g["settling_speed"] for g in grains]
    return section


def _emission_section(emissions, current: dict, bins: int) -> dict:
    """The [emission] section from update_parameters' emissions: a dict,
    one profile for each of the bins classes; a list of dicts, one for each
    class; or "single" for the first class of the current section (a
    dict)."""
    if isinstance(emissions, str) and emissions == "single":
        return {k: [current[k][0]] * bins for k in ("lower", "upper", "profile", "Suzuki_k")}
    shared = isinstance(emissions, dict)
    profiles = [emissions] if shared else emissions
    if not isinstance(profiles, list) or not all(
            isinstance(e, dict) and {"lower", "upper"} <= set(e) and (shared or "class" in e)
            and ("Suzuki_k" in e or "Suzuki_peak" in e) for e in profiles):
        raise ValueError(
            "in update_parameters, emissions must be a dict with the keys 'lower', 'upper' and "
            "either 'Suzuki_k' or 'Suzuki_peak' (and 'profile'), a list of such dicts with the "
            f"key 'class' too, or the string 'single'; received {emissions}")
    profiles = sorted(profiles, key=lambda e: e.get("class", 0))
    section = {
        "lower": [e["lower"] for e in profiles],
        "upper": [e["upper"] for e in profiles],
        "profile": [e.get("profile", 0) for e in profiles],      # 0: Suzuki, 1: uniform
        "Suzuki_k": [Suzuki_k_from_peak(e["Suzuki_peak"], e["lower"], e["upper"])
                     if "Suzuki_peak" in e else e["Suzuki_k"] for e in profiles],
    }
    return {k: v * bins for k, v in section.items()} if shared else section


def _parameter_dict(params) -> dict:
    """The sections of a parameter file that params give (save_parameters)."""
    d = {
        "source": _source_dict(params.source),
        "grains": _grains_dict(params.grains),
        "emission": _emission_dict(params.emission),
        "solver": _solver_dict(params.solver),
        "physical": _physical_dict(params.physical),
    }
    if params.output.Nz > 0:
        d["output"] = _output_dict(params.output)
    return d


def save_parameters(params, file="parameters.toml"):
    if os.path.exists(file):
        print(
            "WARNING: {outname} already exists and will be replaced".format(
                outname=file
            )
        )
    with open(file, "w") as f:
        toml.dump(_parameter_dict(params), f)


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
    density, proportion; lower, upper, Suzuki_k), are required.  Each key
    of [emission] is a number, the same for every grain class, or a list
    of one value per class.  Every other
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
    
    # each key a number, for every class, or a list of one value per class
    params.emission = EmissionParameters()
    e = paramset["emission"]
    n = params.grains.bins
    for key in ("lower", "upper", "Suzuki_k"):
        if key not in e:
            raise ValueError(f"[emission] {key} is required")
    em = {k: per_class(e.get(k, 0), n, f"[emission] {k}")      # profile 0: Suzuki
          for k in ("lower", "upper", "profile", "Suzuki_k")}
    params.emission.from_lists(_f64(em["lower"]), _f64(em["upper"]), _i64(em["profile"]),
                               _f64(em["Suzuki_k"]))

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

