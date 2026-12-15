
from collections import OrderedDict

import numpy as np
from numba import boolean, float64, int64
from numba.experimental import jitclass
from numba.types import unicode_type

solver_spec = OrderedDict()
solver_spec["domX"] = float64  # dimensionless domain length in x
solver_spec["domY"] = float64  # dimensionless domain length in y
solver_spec["minN_log2"] = int64  # log2 minimum number of Chebyshev points
solver_spec["maxN_log2"] = int64  # log2 maximum number of Chebyshev points
solver_spec["Nx_log2"] = int64  # log2 of number of points in x
solver_spec["Ny_log2"] = int64  # log2 of number of points in y
solver_spec["epsilon"] = float64  # tolerance for converged spectral series
solver_spec["fft_tol"] = float64  # tolerance for fft terms, relative to each class's mean mode
solver_spec["fft_window"] = int64  # truncate after this many shells below fft_tol
solver_spec["meps"] = float64  # Machine epsilon
solver_spec["met_cheb_N"] = int64  # points for Chebyshev smoothing of met profiles
solver_spec["z_top"] = float64  # altitude (m) above which met profiles are held constant
solver_spec["upper_map_factor"] = float64  # no longer used (the upper-domain map scale)
solver_spec["element_factor"] = float64  # lower-domain element size / settling-diffusion length
solver_spec["element_split"] = float64  # longest lower element / settling-diffusion length; 0 = no split
solver_spec["emission_breakpoints"] = boolean  # element boundaries at emission ends (always True; False only for tests)
solver_spec["met_fit_tol"] = float64  # largest error of the met profiles fitted on an element
solver_spec["element_min_N_log2"] = int64  # lower elements' ladder start (log2 N); 0 = by epsilon
solver_spec["banded"] = boolean  # banded solves of the vertical equations (core.banded); False = collocation
solver_spec["met_partition"] = unicode_type  # partition of the met profiles: auto, bisect or cost
solver_spec["interest_radius"] = float64  # radius (m) of the area of interest around the vent; 0 = none
solver_spec["interest_extent"] = float64[::1]  # box [xmin, xmax, ymin, ymax] (m from the vent) of the area of interest; empty = none
solver_spec["grain_N_log2"] = int64[::1]  # optional per-grain horizontal resolution (log2); empty = global
solver_spec["grain_dom_log2"] = int64[::1]  # per-grain domain doublings (log2 of the factor); empty = none


@jitclass(solver_spec)
class SolverParameters:
    def __init__(
        self,
        domX=1.5,
        domY=1.5,
        minN_log2=4,
        maxN_log2=0,
        Nx_log2=8,
        Ny_log2=8,
        epsilon=1e-8,
        fft_tol=1e-10,
        met_cheb_N=33,
        z_top=50e3,
        upper_map_factor=10.0,
        element_factor=30.0,
        fft_window=4,
        met_fit_tol=0.0,
        element_min_N_log2=0,
        interest_radius=0.0,
        element_split=5000.0,
        banded=True,
        met_partition="auto",
    ):
        self.meps = np.finfo(np.float64).eps

        self.domX = np.float64(domX)  # Dimensionless domain size in x
        self.domY = np.float64(domY)  # Dimensionless domain size in y

        self.minN_log2 = np.int64(minN_log2)  # Minimum z-resolution (log2)
        # Maximum z-resolution (log2).  0: 9 with the banded solver, whose
        # convergence test is ten times stricter and whose time grows only as
        # N (at epsilon = 1e-10 the coarse classes of 45-50 km plumes need
        # N = 512), and 8 with collocation, whose time grows as N^3.
        self.maxN_log2 = np.int64(maxN_log2) if maxN_log2 != 0 else (9 if banded else 8)

        self.Nx_log2 = np.int64(Nx_log2)  # x-resolution (log2)
        self.Ny_log2 = np.int64(Ny_log2)  # y-resolution (log2)

        self.epsilon = np.float64(epsilon)
        self.fft_tol = np.float64(fft_tol)
        # Fourier truncation: the interior modes are solved shell by shell,
        # max(i, j) = s, and a grain class stops after fft_window
        # consecutive shells whose largest |C0| is below fft_tol |C0(0, 0)|.
        self.fft_window = np.int64(fft_window)

        # Met profiles (winds, settling speed) enter the vertical ODEs as
        # coefficients.  They are represented by a Chebyshev interpolant on
        # met_cheb_N points in each sub-domain so that the ODE coefficients are
        # smooth and the Chebyshev solution converges geometrically.
        self.met_cheb_N = np.int64(met_cheb_N)
        # Above z_top (at least 1.5 H) the met profiles are held constant,
        # and the elements above the plume top end there at the latest
        # (containers.velocities.decay_heights).
        self.z_top = np.float64(z_top)
        # No longer used: the upper domain was mapped with it, and is now
        # elements with a decay condition at the top of the column.
        # Accepted so that older parameter files still read.
        self.upper_map_factor = np.float64(upper_map_factor)
        # The lower domain is split into elements with layers of thickness
        # min(c delta, 1/3) (z/H, c = element_factor, delta the
        # settling-diffusion length) at the ground and below the plume top,
        # so that the boundary layers of coarse grains get their own
        # elements, and fine grains are split into thirds.
        self.element_factor = np.float64(element_factor)
        # Lower elements longer than element_split delta are split into
        # equal parts (0: never; the cap is loosened by 1.25 until there are
        # at most MAX_ELEMENTS).  Coarse grains at small Kappa_v have
        # boundary layers of a few delta in every element; in the long
        # elements between sparse met levels (up to 0.13 H on ERA5) they
        # otherwise need N > 2^maxN_log2.
        self.element_split = np.float64(element_split)
        # Element boundaries at the bottom and top of the emission profile
        # when they lie inside the plume (0 < lower, upper < H), with layers
        # either side.  The source has a jump or a kink there, which
        # otherwise limits the Chebyshev series of the element holding it to
        # algebraic convergence (one Hekla case: over 30 minutes instead of
        # seconds).  Always on; set False only to test what they buy.
        self.emission_breakpoints = True
        # The winds, settling speeds and Kappa_v are fitted on a partition of
        # the lower domain at the met levels, with each piece split until its
        # fit misses the met data by at most met_fit_tol (winds relative to
        # U_scale, settling speeds relative to themselves), with its mean
        # error a tenth of that.  Every met level below the plume top is a
        # boundary unless there are more than 64 (pressure-level data never
        # have), so the winds, linear between levels, are exact.  0 (the
        # default) is automatic: 100 epsilon, at least 1e-4 for a dense
        # profile, loosened up to 1e-3 if the profiles need more than 128
        # pieces; the result records the tolerance used.  It bounds the fits,
        # not the solution, whose error follows the fits' bias.  (One fit
        # over [0, H] was 0.1-1% out on reanalysis levels.)
        self.met_fit_tol = np.float64(met_fit_tol)
        # The lower elements start their Chebyshev ladder at N =
        # 2^element_floor_log2() (or minN, if larger): element_min_N_log2,
        # or with 0 (the default) 5 (N = 32) when epsilon <= 1e-10 and 6
        # (N = 64) otherwise.  At epsilon = 1e-8, N = 32 lets the chop test
        # accept series resolved only to about epsilon (errors up to 2
        # epsilon, against epsilon/3 from N = 64); at 1e-10 the two agree to
        # about epsilon or better (2e-13 on Hekla, where N = 32 is 15-30%
        # faster at 256^2-1024^2).
        self.element_min_N_log2 = np.int64(element_min_N_log2)
        # The vertical equations are solved as banded ultraspherical systems
        # (core.banded; the default) or, with False, by collocation
        # (core.core).  Same elements, coefficients and convergence test; the
        # banded solver is about ten times faster.
        self.banded = banded
        # How the partition of the met profiles is chosen, every piece within
        # met_fit_tol either way: "bisect" splits a piece at the met level
        # nearest its middle until a fit on at most met_cheb_N points is
        # accurate (containers.velocities.profile_partition); "cost" takes
        # the partition with the least banded solve time (cost_partition);
        # "auto" (the default) is "cost" with banded, else "bisect".
        self.met_partition = met_partition
        # The radius (m) of the area of interest around the vent (0: none,
        # the default).  The model is for proximal to medial deposits; with
        # interest_radius > 0, each grain class's emission is cut at the
        # height above which its ash lands beyond INTEREST_MARGIN times this
        # radius (its advected settling trajectory), that ash is not
        # modelled, and the class's domain is sized from the cut.  Fine
        # grains, most of whose mass travels far, then need far smaller
        # domains and grids.
        self.interest_radius = np.float64(interest_radius)
        # The area of interest as a box, [xmin, xmax, ymin, ymax] (m from the
        # vent; empty: none, the default), e.g. the extent of the rasters
        # made from the result.  When set it replaces interest_radius: each
        # grain class's emission is cut at the height above which its ash
        # lands outside the box padded on every side by (INTEREST_MARGIN - 1)
        # times the distance of the box's furthest corner from the vent, and
        # resolve_load resolves the contour inside the box only.  Set with
        # set_interest_extent().
        self.interest_extent = np.zeros(0, dtype=np.float64)
        # Optional per-grain horizontal resolution, log2 of the number of
        # Fourier modes in each direction (empty: every grain uses
        # Nx_log2/Ny_log2).  Set with set_grain_N_log2().  A grain with
        # grain_N_log2 = n is solved only for |kx|, |ky| <= 2^n / 2; on the
        # global grid this is exactly its 2^n solution interpolated by
        # zero-padding, so results combine as before.
        self.grain_N_log2 = np.zeros(0, dtype=np.int64)
        # Optional per-grain domain doublings: grain class j's domain is
        # 2^grain_dom_log2[j] times the one domX, domY give (empty: none).
        # resolve_load doubles the domain of a class whose deposit reaches
        # its edge.  Set with set_grain_dom_log2().
        self.grain_dom_log2 = np.zeros(0, dtype=np.int64)

    def set_interest_extent(self, extent):
        """Set the area of interest's box from a float64 array [xmin, xmax,
        ymin, ymax] (m from the vent); an empty array: none."""
        self.interest_extent = extent.copy()

    def has_interest_area(self):
        """Whether an area of interest is set (interest_extent or
        interest_radius)."""
        return self.interest_extent.size == 4 or self.interest_radius > 0

    def set_grain_N_log2(self, n_log2):
        """Set per-grain resolutions from an int64 array of log2 sizes, one
        per grain class; an empty array restores the global resolution."""
        self.grain_N_log2 = n_log2.copy()

    def set_grain_dom_log2(self, d_log2):
        """Set per-grain domain doublings from an int64 array, one per grain
        class; an empty array: none."""
        self.grain_dom_log2 = d_log2.copy()

    def grain_dom_factor(self, grain_i):
        """Factor by which grain class grain_i's domain is enlarged."""
        if self.grain_dom_log2.size == 0:
            return 1.0
        return 2.0 ** self.grain_dom_log2[grain_i]

    def element_floor_log2(self):
        """log2 of the N at which the lower elements' ladders start."""
        if self.element_min_N_log2 > 0:
            return self.element_min_N_log2
        if self.epsilon <= 1e-10:
            return 5
        return 6

    def partition_by_cost(self):
        """Whether the met partition is chosen by cost (met_partition)."""
        return self.met_partition == "cost" or (self.met_partition == "auto" and self.banded)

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
        for n in self.grain_dom_log2:
            if n < 0:
                raise ValueError("In SolverParameters, must have grain_dom_log2 >= 0")
        if self.met_cheb_N < 3:
            raise ValueError("In SolverParameters, must have met_cheb_N>=3")
        if self.element_factor <= 0:
            raise ValueError("In SolverParameters, must have element_factor>0")
        if self.element_split < 0:
            raise ValueError("In SolverParameters, must have element_split >= 0 (0: no split)")
        if self.met_fit_tol < 0:
            raise ValueError("In SolverParameters, must have met_fit_tol >= 0 (0: automatic)")
        if self.met_partition not in ("auto", "bisect", "cost"):
            raise ValueError("In SolverParameters, met_partition must be auto, bisect or cost")
        if self.z_top <= 0:
            raise ValueError("In SolverParameters, must have z_top>0")
        if self.interest_radius < 0:
            raise ValueError("In SolverParameters, must have interest_radius >= 0 (0: none)")
        if self.interest_extent.size != 0:
            e = self.interest_extent
            if e.size != 4 or not (e[0] < e[1] and e[2] < e[3]):
                raise ValueError("In SolverParameters, interest_extent must be [xmin, xmax, ymin, ymax] "
                                 "with xmin < xmax and ymin < ymax")
        if self.element_min_N_log2 != 0 and self.element_min_N_log2 < 4:
            raise ValueError("In SolverParameters, must have element_min_N_log2 = 0 (automatic) or >= 4")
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
        if self.banded:
            print("  Vertical solver: banded (banded = True)")
        else:
            print("  Vertical solver: collocation (banded = False)")
        print("  Partition of the met profiles, met_partition = ", self.met_partition)
        print("  Tolerance for Chebyshev series, epsilon = ", self.epsilon)
        print("  Tolerance for FFT terms (relative to the mean mode), fft_tol = ", self.fft_tol)
        print("  Shells below fft_tol before truncating, fft_window = ", self.fft_window)
        print("  Chebyshev points for met profiles, met_cheb_N = ", self.met_cheb_N)
        print("  Met profiles held constant above z_top (m) = ", self.z_top)
        print("  Lower-domain element factor, element_factor = ", self.element_factor)
        print("  Longest lower element (settling-diffusion lengths), element_split = ", self.element_split)
        if self.met_fit_tol == 0:
            print("  Met profile fit tolerance on the lower domain, met_fit_tol = 0 (automatic)")
        else:
            print("  Met profile fit tolerance on the lower domain, met_fit_tol = ", self.met_fit_tol)
        print("  Lower elements start at N = ", 2**self.element_floor_log2(),
              " (element_min_N_log2 = ", self.element_min_N_log2, ", 0 = by epsilon)")
        if self.interest_extent.size == 4:
            print("  Area of interest: box (m from the vent), interest_extent = ", self.interest_extent)
        elif self.interest_radius > 0:
            print("  Area of interest: radius (m), interest_radius = ", self.interest_radius)
        if self.grain_N_log2.size > 0:
            print("  Per-grain resolution (log2), grain_N_log2 = ", self.grain_N_log2)
        if self.grain_dom_log2.size > 0:
            print("  Per-grain domain doublings, grain_dom_log2 = ", self.grain_dom_log2)
        print("  Resolution in x, Nx = ", self.Nx, " (Nx_log2 = ", self.Nx_log2, ")")
        print("  Resolution in y, Ny = ", self.Ny, " (Ny_log2 = ", self.Ny_log2, ")")
        print("********************")


# pylint: disable=E1101
SolverParameters_type = SolverParameters.class_type.instance_type

def _solver_dict(p):
    return {
        'domX': float(p.domX),
        'domY': float(p.domY),
        'minN_log2': int(p.minN_log2),
        'maxN_log2': int(p.maxN_log2),
        'Nx_log2': int(p.Nx_log2),
        'Ny_log2': int(p.Ny_log2),
        'epsilon': float(p.epsilon),
        'fft_tol': float(p.fft_tol),
        'fft_window': int(p.fft_window),
        'met_cheb_N': int(p.met_cheb_N),
        'z_top': float(p.z_top),
        'element_factor': float(p.element_factor),
        'element_split': float(p.element_split),
        'met_fit_tol': float(p.met_fit_tol),
        'grain_N_log2': [int(n) for n in p.grain_N_log2],
        'grain_dom_log2': [int(n) for n in p.grain_dom_log2],
        'element_min_N_log2': int(p.element_min_N_log2),
        'banded': bool(p.banded),
        'met_partition': str(p.met_partition),
        'interest_radius': float(p.interest_radius),
        'interest_extent': [float(e) for e in p.interest_extent],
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
        (p1.fft_tol == p2.fft_tol) and
        (p1.fft_window == p2.fft_window) and
        (p1.met_cheb_N == p2.met_cheb_N) and
        (p1.z_top == p2.z_top) and
        (p1.element_factor == p2.element_factor) and
        (p1.element_split == p2.element_split) and
        (p1.emission_breakpoints == p2.emission_breakpoints) and
        (p1.met_fit_tol == p2.met_fit_tol) and
        (p1.element_min_N_log2 == p2.element_min_N_log2) and
        (p1.banded == p2.banded) and
        (p1.met_partition == p2.met_partition) and
        (p1.interest_radius == p2.interest_radius) and
        (list(p1.interest_extent) == list(p2.interest_extent)) and
        (list(p1.grain_N_log2) == list(p2.grain_N_log2)) and
        (list(p1.grain_dom_log2) == list(p2.grain_dom_log2))
    )
    return test