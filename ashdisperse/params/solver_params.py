
from collections import OrderedDict

import numpy as np
from numba import boolean, float64, int64
from numba.experimental import jitclass

solver_spec = OrderedDict()
solver_spec["domX"] = float64  # dimensionless domain length in x
solver_spec["domY"] = float64  # dimensionless domain length in y
solver_spec["minN_log2"] = int64  # log2 minimum number of Chebyshev points
solver_spec["maxN_log2"] = int64  # log2 maximum number of Chebyshev points
solver_spec["Nx_log2"] = int64  # log2 of number of points in x
solver_spec["Ny_log2"] = int64  # log2 of number of points in y
solver_spec["epsilon"] = float64  # tolerance for converged spectral series
solver_spec["plateau_factor"] = float64  # factor above noise plateau to treat as meaningful (e.g. 10 for conservative, 3 for aggressive)
solver_spec["fft_tol"] = float64  # tolerance for fft terms
solver_spec["fft_window"] = int64  # truncate after this many shells below fft_tol
solver_spec["meps"] = float64  # Machine epsilon
solver_spec["met_cheb_N"] = int64  # points for Chebyshev smoothing of met profiles
solver_spec["z_top"] = float64  # altitude (m) above which met profiles are held constant
solver_spec["upper_map_factor"] = float64  # upper-domain map scale / settling-diffusion length
solver_spec["upper_map_exponential"] = boolean  # upper-domain map: exponential (True) or algebraic
solver_spec["element_factor"] = float64  # lower-domain element size / settling-diffusion length
solver_spec["emission_breakpoints"] = boolean  # element boundaries at emission ends inside the plume
solver_spec["met_elements"] = boolean  # element boundaries at met levels where the met profiles need them
solver_spec["met_fit_tol"] = float64  # largest error of the met profiles fitted on an element
solver_spec["grain_N_log2"] = int64[::1]  # optional per-grain horizontal resolution (log2); empty = global


@jitclass(solver_spec)
class SolverParameters:
    def __init__(
        self,
        domX=1.5,
        domY=1.5,
        minN_log2=4,
        maxN_log2=8,
        Nx_log2=8,
        Ny_log2=8,
        epsilon=1e-8,
        plateau_factor=10.0,
        fft_tol=1e-10,
        met_cheb_N=33,
        z_top=50e3,
        upper_map_factor=10.0,
        element_factor=30.0,
        upper_map_exponential=True,
        emission_breakpoints=True,
        fft_window=4,
        met_elements=True,
        met_fit_tol=1e-4,
    ):
        self.meps = np.finfo(np.float64).eps

        self.domX = np.float64(domX)  # Dimensionless domain size in x
        self.domY = np.float64(domY)  # Dimensionless domain size in y

        self.minN_log2 = np.int64(minN_log2)  # Minimum z-resolution (log2)
        self.maxN_log2 = np.int64(maxN_log2)  # Maximum z-resolution (log2)

        self.Nx_log2 = np.int64(Nx_log2)  # x-resolution (log2)
        self.Ny_log2 = np.int64(Ny_log2)  # y-resolution (log2)

        self.epsilon = np.float64(epsilon)
        self.plateau_factor = np.float64(plateau_factor)
        self.fft_tol = np.float64(fft_tol)
        # Fourier truncation: the interior modes are solved shell by shell,
        # max(i, j) = s, and a grain class stops after fft_window
        # consecutive shells whose largest |C0| is below fft_tol.
        self.fft_window = np.int64(fft_window)

        # Met profiles (winds, settling speed) enter the vertical ODEs as
        # coefficients.  They are represented by a Chebyshev interpolant on
        # met_cheb_N points in each sub-domain so that the ODE coefficients are
        # smooth and the Chebyshev solution converges geometrically.
        self.met_cheb_N = np.int64(met_cheb_N)
        # Above z_top the met profiles are held constant.  Without this the
        # upper (semi-infinite) domain samples altitudes up to ~1e8 m where the
        # settling speed of coarse grains overflows.
        self.z_top = np.float64(z_top)
        # The upper (z > H) domain is mapped to x in [-1, 1) by
        #   exponential (default): z/H = 1 - ell log((1 - x)/2)
        #   algebraic:             z/H = 1 + ell (1 + x)/(1 - x)
        # with ell = upper_map_factor * (settling-diffusion length), clipped
        # to [1e-4, 1].  upper_map_factor <= 0 gives ell = 1.  The solution
        # above the plume decays like exp(-(z - H)/delta); the exponential
        # map turns that into ((1 - x)/2)^(ell/delta), nearly a polynomial,
        # so the upper solves converge at smaller N.  The two maps agree to
        # the solver tolerance; the algebraic map is the earlier behaviour.
        self.upper_map_factor = np.float64(upper_map_factor)
        self.upper_map_exponential = upper_map_exponential
        # For grains whose settling-diffusion length delta is small, the lower
        # domain is split into elements [0, c delta], [c delta, 1 - c delta],
        # [1 - c delta, 1] (z/H, c = element_factor) so that the layers at the
        # ground and below the plume top each get their own element.
        # element_factor <= 0 keeps a single lower domain.
        self.element_factor = np.float64(element_factor)
        # With element_factor > 0, also put element boundaries at the bottom
        # and top of the emission profile when they lie inside the plume
        # (0 < lower, upper < H), with layers either side.  The source has a
        # jump or a kink there, which otherwise limits the Chebyshev series
        # of the element holding it to algebraic convergence.  Profiles over
        # the whole plume get the three-element layout either way.
        self.emission_breakpoints = emission_breakpoints
        # With element_factor > 0, fit the winds, settling speeds and Kappa_v
        # on each lower element, and split elements at met levels until those
        # fits (met_cheb_N points) miss the met data by at most met_fit_tol
        # (winds relative to U_scale, settling speeds relative to themselves).
        # The data are linear between levels, so small met_fit_tol puts a
        # boundary at every level and the ODE coefficients are the data
        # themselves.  One fit over [0, H] (met_elements False, the earlier
        # treatment) is 0.1-1% out on reanalysis levels.
        self.met_elements = met_elements
        self.met_fit_tol = np.float64(met_fit_tol)
        # Optional per-grain horizontal resolution, log2 of the number of
        # Fourier modes in each direction (empty: every grain uses
        # Nx_log2/Ny_log2).  Set with set_grain_N_log2().  A grain with
        # grain_N_log2 = n is solved only for |kx|, |ky| <= 2^n / 2; on the
        # global grid this is exactly its 2^n solution interpolated by
        # zero-padding, so results combine as before.
        self.grain_N_log2 = np.zeros(0, dtype=np.int64)

    def set_grain_N_log2(self, n_log2):
        """Set per-grain resolutions from an int64 array of log2 sizes, one
        per grain class; an empty array restores the global resolution."""
        self.grain_N_log2 = n_log2.copy()

    def grain_Nx(self, grain_i):
        """Number of Fourier modes in x used for grain class grain_i."""
        if self.grain_N_log2.size == 0:
            return 2**self.Nx_log2
        return 2 ** min(self.grain_N_log2[grain_i], self.Nx_log2)

    def grain_Ny(self, grain_i):
        """Number of Fourier modes in y used for grain class grain_i."""
        if self.grain_N_log2.size == 0:
            return 2**self.Ny_log2
        return 2 ** min(self.grain_N_log2[grain_i], self.Ny_log2)

    def validate(self):
        if self.domX < 0:
            raise ValueError("In SolverParameters, must have domX>0")
        if self.domY < 0:
            raise ValueError("In SolverParameters, must have domY>0")
        if self.minN_log2 < 0:
            raise ValueError("In SolverParameters, must have minN_log2>0")
        if self.maxN_log2 < 0:
            raise ValueError("In SolverParameters, must have maxN_log2>0")
        if self.minN_log2 > self.maxN_log2:
            raise ValueError("In SolverParameters, must have minN_log2 < maxN_log2")
        if self.Nx_log2 < 0:
            raise ValueError("In SolverParameters, must have Nx_log2>0")
        if self.Ny_log2 < 0:
            raise ValueError("In SolverParameters, must have Ny_log2>0")
        if self.fft_window < 1:
            raise ValueError("In SolverParameters, must have fft_window >= 1")
        if self.epsilon < 0:
            raise ValueError("In SolverParameters, must have epsilon>0")
        if self.plateau_factor < 1:
            raise ValueError("In SolverParameters, must have plateau_factor>=1")
        if self.epsilon < self.meps:
            print(
                f"In SolverParameters, must have epsilon >= machine epsilon = {self.meps}\n \
                Setting epsilon = {self.meps}")
            self.epsilon = self.meps
        if self.fft_tol < 0:
            raise ValueError("In SolverParameters, must have fft_tol>0")
        for n in self.grain_N_log2:
            if n < 2:
                raise ValueError("In SolverParameters, must have grain_N_log2 >= 2")
            if n > self.Nx_log2 or n > self.Ny_log2:
                raise ValueError(
                    "In SolverParameters, grain_N_log2 must not exceed Nx_log2 and Ny_log2; "
                    "increase Nx_log2/Ny_log2 to the largest per-grain value")
        if self.met_cheb_N < 3:
            raise ValueError("In SolverParameters, must have met_cheb_N>=3")
        if self.met_fit_tol <= 0:
            raise ValueError("In SolverParameters, must have met_fit_tol>0")
        if self.z_top <= 0:
            raise ValueError("In SolverParameters, must have z_top>0")
        # if self.fft_tol < 10 * self.meps:
        #     raise ValueError(
        #         f"In SolverParameters, must have fft_tol >= 10*machine epsilon = {10 * self.meps}"
        #     )
        return 1        

    @property
    def Nx(self):
        return 2**self.Nx_log2
    
    @property
    def Ny(self):
        return 2**self.Ny_log2

    @property
    def minN(self):
        return 2**self.minN_log2
    
    @property
    def maxN(self):
        return 2**self.maxN_log2
    
    @property
    def chebIts(self):
        return self.maxN_log2 - self.minN_log2 + 1

    def describe(self):
        print("Solver parameters for AshDisperse")
        print("  Dimensionless domain size in x, domX = ", self.domX)
        print("  Dimensionless domain size in y, domY = ", self.domY)
        print(
            "  Minimum resolution in z, minN = ",
            self.minN,
            " (minN_log2 = ",
            self.minN_log2,
            ")",
        )
        print(
            "  Maximum resolution in z, maxN = ",
            self.maxN,
            " (maxN_log2 = ",
            self.maxN_log2,
            ")",
        )
        print("  Number of Chebyshev iterates = ", self.chebIts)
        print("  Tolerance for Chebyshev series, epsilon = ", self.epsilon)
        print("  Noise plateau factor for Chebyshev series, plateau_factor = ", self.plateau_factor)
        print("  Tolerance for FFT terms, fft_tol = ", self.fft_tol)
        print("  Shells below fft_tol before truncating, fft_window = ", self.fft_window)
        print("  Chebyshev points for met profiles, met_cheb_N = ", self.met_cheb_N)
        print("  Met profiles held constant above z_top (m) = ", self.z_top)
        print("  Upper-domain map factor, upper_map_factor = ", self.upper_map_factor)
        if self.upper_map_exponential:
            print("  Upper-domain map, upper_map = exponential")
        else:
            print("  Upper-domain map, upper_map = algebraic")
        print("  Lower-domain element factor, element_factor = ", self.element_factor)
        print("  Element boundaries at emission ends, emission_breakpoints = ", self.emission_breakpoints)
        print("  Element boundaries at met levels, met_elements = ", self.met_elements)
        print("  Met profile fit tolerance on elements, met_fit_tol = ", self.met_fit_tol)
        if self.grain_N_log2.size > 0:
            print("  Per-grain resolution (log2), grain_N_log2 = ", self.grain_N_log2)
        print("  Resolution in x, Nx = ", self.Nx, " (Nx_log2 = ", self.Nx_log2, ")")
        print("  Resolution in y, Ny = ", self.Ny, " (Ny_log2 = ", self.Ny_log2, ")")
        print("********************")


# pylint: disable=E1101
SolverParameters_type = SolverParameters.class_type.instance_type

def upper_map_flag(upper_map) -> bool:
    """True for the exponential upper-domain map, False for the algebraic one."""
    if isinstance(upper_map, (bool, np.bool_)):
        return bool(upper_map)
    name = str(upper_map).strip().lower()
    if name == "exponential":
        return True
    if name == "algebraic":
        return False
    raise ValueError(
        f"upper_map must be 'exponential' or 'algebraic', not {upper_map!r}"
    )


def _solver_dict(p):
    return {
        'domX': float(p.domX),
        'domY': float(p.domY),
        'minN_log2': int(p.minN_log2),
        'maxN_log2': int(p.maxN_log2),
        'Nx_log2': int(p.Nx_log2),
        'Ny_log2': int(p.Ny_log2),
        'epsilon': float(p.epsilon),
        'plateau_factor': float(p.plateau_factor),
        'fft_tol': float(p.fft_tol),
        'fft_window': int(p.fft_window),
        'met_cheb_N': int(p.met_cheb_N),
        'z_top': float(p.z_top),
        'upper_map_factor': float(p.upper_map_factor),
        'upper_map': 'exponential' if p.upper_map_exponential else 'algebraic',
        'element_factor': float(p.element_factor),
        'emission_breakpoints': bool(p.emission_breakpoints),
        'met_elements': bool(p.met_elements),
        'met_fit_tol': float(p.met_fit_tol),
        'grain_N_log2': [int(n) for n in p.grain_N_log2],
    }

def _solver_params_equal(p1: SolverParameters, p2: SolverParameters) -> bool:
    test = (
        (p1.domX == p2.domX) and
        (p1.domY == p2.domY) and
        (p1.minN_log2 == p2.minN_log2) and
        (p1.maxN_log2 == p2.maxN_log2) and
        (p1.Nx_log2 == p2.Nx_log2) and
        (p1.Ny_log2 == p2.Ny_log2) and
        (p1.epsilon == p2.epsilon) and
        (p1.plateau_factor == p2.plateau_factor) and
        (p1.fft_tol == p2.fft_tol) and
        (p1.fft_window == p2.fft_window) and
        (p1.met_cheb_N == p2.met_cheb_N) and
        (p1.z_top == p2.z_top) and
        (p1.upper_map_factor == p2.upper_map_factor) and
        (p1.upper_map_exponential == p2.upper_map_exponential) and
        (p1.element_factor == p2.element_factor) and
        (p1.emission_breakpoints == p2.emission_breakpoints) and
        (p1.met_elements == p2.met_elements) and
        (p1.met_fit_tol == p2.met_fit_tol) and
        (list(p1.grain_N_log2) == list(p2.grain_N_log2))
    )
    return test