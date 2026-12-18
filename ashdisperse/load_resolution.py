"""Choose the horizontal resolution of each grain class so that the
min_load contour of the total ground load is resolved: it moves by no more
than a given distance, and the load is nowhere wrong by enough to draw a
spurious contour.

The ground load of grain class g is A_g sum_k C0_k exp(i k.x) (A_g: load
per unit coefficient, the class's mean load / |C0(0, 0)|), and each
Fourier coefficient C0_k is computed exactly for its mode, whatever the
grid.  The error of a grid is therefore the sum of the modes it leaves out:
the tail of the spectrum beyond the edge of the class's grid.

A load error dL at a point of the contour moves the contour by
dL / |grad L|.  resolve_load evaluates the total load and its gradient
exactly on a common grid over the contour, and predicts each class's
contribution there as its outermost octave of modes (evaluated at the
contour) times the ratio of its estimated tail to that octave.  The tail is
estimated from the decay of the outermost shells, with a safety factor.  The
class with the largest predicted shift is refined (its grid doubled, reusing
the solved modes: refine) until the predicted shift is within contour_tol.
Each refinement then measures the shift the class's new modes actually make;
when that exceeds the prediction (a spectrum with two scales, e.g. a narrow
near-vent deposit under a broad one, decays slowly further out than the
outer shells suggest), the class's estimates are scaled up by the ratio from
then on.  Before stopping, each class that matters at the contour (predicted
shift at least CHECK_FRACTION of contour_tol) is refined once if it has not
been, unless its decay is established: the shifts of its last three octaves
of modes at the contour fall by DECAY_RATIO or more from one to the next, so
that its tail extrapolates (classes whose octaves do not shrink, e.g. one
ringing from an under-resolved near-vent deposit, are the ones whose
estimates were found too low).  The sum over the classes of the (scaled) tail estimates, a bound
of the load error anywhere, is kept within error (default min_load / 2), so
that no spurious contour appears away from the true one.

Only the contour inside the area of interest counts: the box `extent`
(xmin, xmax, ymin, ymax, m from the vent), by default solver.interest_extent
(such as the extent of the rasters made from the result), else the disc of
radius solver.interest_radius when set, else everywhere.

Each class has its own periodic domain, sized from its estimated dispersal
(domX, domY).  When the deposit of a class reaches the edge of its domain
(the load there is above the class's estimated load error, and the edge
loads of all the classes sum to more than error), its field would be cut
there and the ash beyond would wrap around to the other side.  resolve_load
then doubles that class's domain in x and y (solver.grain_dom_log2), and
its grid with it, so that its resolution is kept and every mode already
solved is reused (a mode depends only on its physical wavenumber).  With an
area of interest a domain is not doubled once it holds everywhere the
modelled ash is sent: the padded box of solver.interest_extent, or the disc
of INTEREST_MARGIN times solver.interest_radius.
"""
import warnings
from dataclasses import dataclass, field

import numpy as np

from .ashdisperse import GrainResolutionWarning, refine, solve
from .interest import interest_half_widths
from .interface.interface import report_cuts_once
from .params.params import copy_parameters
from .utilities.labels import class_labels, classes_label, grid_label, km, load
from .warn import AshDisperseWarning, warn

# The shell estimate of the omitted |C0| is 0.5-1.3 times the omitted sum
# on the Hekla case (ERA5, five classes 1 mm to 30 um, 32² to 128², against
# the modes of a 256² solve; low where the spectra decay more slowly further
# out), and that sum bounds the error of the load (which was 0.35-1 times
# it there).  3 keeps the estimate above the error.
TAIL_SAFETY = 3.0


#: the contour is located on a common grid of this many points across the
#: larger side of its box (the load and its gradient are exact there)
CONTOUR_GRID_POINTS = 1024
#: |grad L| on the contour is floored at this fraction of its median, so that
#: a nearly flat stretch (where the contour is ill-defined) does not demand
#: unbounded resolution
GRADIENT_FLOOR = 0.01
#: the default contour_tol, as a fraction of the contour's size
#: (sqrt of the area inside it)
CONTOUR_TOL_REL = 0.005
#: before stopping, each class whose predicted shift is at least this fraction
#: of contour_tol, and whose decay is not established (DECAY_RATIO), is
#: refined once (if it has not been), so that its estimate has been checked
CHECK_FRACTION = 0.1
#: a class's decay is established when the shift its outermost octave of
#: modes makes at the contour is at most this fraction of that of the octave
#: before, and that at most this fraction of the one before it
DECAY_RATIO = 0.5


class WrapAroundWarning(AshDisperseWarning):
    """The ground load at the edge of a grain class's (periodic) domain is
    above the error: the deposit wraps around and re-enters at the other
    side."""


class ResolutionLimitWarning(AshDisperseWarning):
    """A grain class needs more horizontal resolution than max_N_log2 or
    max_memory_GB allow; the contour (or load) is not resolved to the
    tolerance requested."""


@dataclass
class LoadResolution:
    """What resolve_load chose and estimated (one entry per grain class;
    loads in kg/m^2, distances in m)."""
    min_load: float
    error: float                   # bound on the load error anywhere
    contour_tol: float             # allowed shift of the min_load contour
    contour_shift: float           # predicted largest shift of the contour
    contour_size: float            # sqrt of the area inside the contour (0: none)
    grain_N_log2: np.ndarray       # resolution of each class (log2)
    load_error: np.ndarray         # estimated largest error of its load (scaled)
    shift: np.ndarray              # its predicted contribution to the contour shift
    octave_ratio: np.ndarray       # larger ratio of the contour shifts of its last three octaves (nan: none)
    estimate_scale: np.ndarray     # factor its estimates were scaled up by (self-check)
    edge_load: np.ndarray          # largest load on the edge of its domain
    grain_dom_log2: np.ndarray     # doublings of its domain
    peak_load: np.ndarray          # largest load of the class
    resolved: bool                 # contour_shift <= contour_tol and sum(load_error) <= error
    wraps: bool                    # sum of edge_load > error
    limited: bool                  # stopped at max_N_log2 / max_memory_GB
    steps: int                     # refinements made
    diameter: np.ndarray = field(default_factory=lambda: np.zeros(0))   # of each class (m)

    def _labels(self) -> list[str]:
        if self.diameter.size == self.grain_N_log2.size:
            return class_labels(self.diameter)
        return [f"class {g}" for g in range(self.grain_N_log2.size)]

    def summary(self) -> str:
        """What resolve_load prints: whether the contour is resolved, how
        well, and the grids, in a few lines (str(self): every estimate)."""
        n = ("at the first solve" if self.steps == 0 else
             f"after {self.steps} refinement" + ("" if self.steps == 1 else "s"))
        within = f"the load within {load(self.load_error.sum())}"
        if self.contour_size <= 0:
            head = (f"The load does not reach {self.min_load:g} kg/m² anywhere, so there is no contour "
                    f"to resolve; the load is within {load(self.load_error.sum())} (asked: {self.error:g} kg/m²).")
        elif self.resolved:
            head = (f"Resolved {n}: the {self.min_load:g} kg/m² contour (about "
                    f"{km(self.contour_size)} across) is within {km(self.contour_shift)}, and "
                    f"{within}, of the exact solution.")
        else:
            head = (f"Not resolved {n}: the {self.min_load:g} kg/m² contour may be out by up to "
                    f"{km(self.contour_shift)} (asked: {km(self.contour_tol)}), and the load by "
                    f"{load(self.load_error.sum())} (asked: {self.error:g} kg/m²).")
        if self.wraps:
            head += " But the deposit wraps around the domain (see the warning)."
        return head + "\n  Grids: " + self._grids() + "."

    def _grids(self) -> str:
        """The grids of the classes, the most common last ("for the rest")."""
        labels = self._labels()
        dom = (self.grain_dom_log2 if self.grain_dom_log2.size == self.grain_N_log2.size
               else np.zeros(self.grain_N_log2.size, dtype=np.int64))
        keys = [(int(n), int(d)) for n, d in zip(self.grain_N_log2, dom)]
        groups = {k: [g for g, kk in enumerate(keys) if kk == k] for k in dict.fromkeys(keys)}
        if len(groups) == 1:
            return f"{grid_label(*keys[0])} for every class"
        d = self.diameter if self.diameter.size else np.arange(len(labels), 0, -1)
        common = max(groups, key=lambda k: len(groups[k]))
        if len(groups[common]) < 2:          # "for the rest" only for several classes
            common = None
        parts = [f"{grid_label(*k)} for {classes_label(labels, d, g)}"
                 for k, g in sorted(groups.items(), reverse=True) if k != common]
        return "; ".join(parts + ([f"{grid_label(*common)} for the rest"] if common else []))

    def __str__(self):
        if self.contour_size > 0:
            c = (f"contour shift {self.contour_shift / 1e3:.3g} km (tolerance {self.contour_tol / 1e3:.3g} km, "
                 f"contour size {self.contour_size / 1e3:.3g} km), ")
        else:
            c = "no contour, "
        lines = [f"min_load {self.min_load:g} kg/m²: {c}load error {self.load_error.sum():.2g} kg/m² "
                 f"(bound {self.error:g}): {'resolved' if self.resolved else 'not resolved'}, "
                 f"{self.steps} refinement" + ("" if self.steps == 1 else "s")]
        labels = self._labels()
        for g in range(self.grain_N_log2.size):
            sc = f", estimates x{self.estimate_scale[g]:.2g}" if self.estimate_scale[g] > 1 else ""
            q = self.octave_ratio[g]
            oc = f" (octave ratio {q:.2g})" if np.isfinite(q) else ""
            dom = (f" (domain x{2 ** int(self.grain_dom_log2[g])})"
                   if self.grain_dom_log2.size and self.grain_dom_log2[g] > 0 else "")
            lines.append(f"  class {g} ({labels[g]}): grid 2^{self.grain_N_log2[g]}{dom}, contour shift "
                         f"{self.shift[g] / 1e3:.2g} km{oc}, load error {self.load_error[g]:.2g}{sc}, "
                         f"peak {self.peak_load[g]:.3g}, at the domain edge {self.edge_load[g]:.2g}")
        if self.wraps:
            lines.append("  the deposit wraps around the domain (raise domX, domY)")
        return "\n".join(lines)


def _shell_sums(C, cx, cy):
    """Sums of |C| over the shells s = max(i, |j|) of the full kx, ky plane
    (the rfft half plane counted twice off i = 0), i <= cx, |j| <= cy; a
    rectangular grid is scaled to a square shell index."""
    Ny = C.shape[0]
    c = max(cx, cy)
    i = np.arange(C.shape[1])[None, :]
    j = np.arange(Ny)[:, None]
    jp = np.minimum(j, Ny - j)
    s = np.maximum(np.rint(i * c / cx), np.rint(jp * c / cy)).astype(np.int64)
    inside = (i <= cx) & (jp <= cy)
    a = np.where(inside, np.abs(C) * np.where(i == 0, 1.0, 2.0), 0.0)
    s = np.where(inside, s, 0)
    return np.bincount(s.ravel(), a.ravel(), minlength=c + 1)[: c + 1]


def _tail(R):
    """Sum of the |C| a grid leaves out, given its shell sums R (shells
    0 .. c, c = N/2).  The last shell is the Nyquist one, of which the grid
    holds only one of each +-N/2 pair; the decay per mode (shell length
    ~ s) is fitted over the outer quarter of the complete shells 0 .. c - 1
    and extrapolated from shell c - 1, and the part of shell c the grid
    holds is subtracted."""
    c = R.size - 1
    if c < 1:
        return np.inf
    if R[c] == 0.0 and R[c - 1] == 0.0:
        return 0.0            # truncated (fft_tol) before the edge
    se = c - 1
    d = max(1, se // 4)
    if se - d <= 0 or R[se - d] == 0.0:
        return np.inf
    rho = ((R[se] / se) / (R[se - d] / (se - d))) ** (1.0 / d)
    if rho >= 1.0:
        return np.inf
    beyond = R[se] * (rho / (1.0 - rho) + rho / (se * (1.0 - rho) ** 2))
    return max(beyond - R[c], 0.5 * beyond)


def _class_estimates(result):
    """Per class: estimated load error (the tail), load of its outermost
    octave of modes (shells above c/2; summed |C|, so a bound), largest load
    on the domain edge and peak load (kg/m^2)."""
    p = result.params
    s = p.solver
    Ng = p.grains.bins
    err = np.zeros(Ng)
    band = np.zeros(Ng)
    edge = np.zeros(Ng)
    peak = np.zeros(Ng)
    for g in range(Ng):
        load = result.SettlingFlux[:, :, g] * p.source.duration
        peak[g] = load.max()
        edge[g] = max(np.abs(load[0, :]).max(), np.abs(load[-1, :]).max(),
                      np.abs(load[:, 0]).max(), np.abs(load[:, -1]).max())
        C = result.C0_FT[:, :, g]
        c00 = abs(C[0, 0])
        if c00 == 0.0:
            continue
        per_coeff = load.mean() / c00        # kg/m^2 per unit |C0_k|
        R = _shell_sums(C, s.grain_Nx(g) // 2, s.grain_Ny(g) // 2)
        err[g] = TAIL_SAFETY * per_coeff * _tail(R)
        band[g] = per_coeff * R[R.size // 2 + 1:].sum()
    return err, band, edge, peak


def _band_mask(result, g, k=0):
    """The modes of class g's k-th octave from the outermost (shells in
    (c/2^(k+1), c/2^k]), on the result's rfft half plane."""
    s = result.params.solver
    cx, cy = s.grain_Nx(g) // 2, s.grain_Ny(g) // 2
    Ny, Nh = result.C0_FT.shape[:2]
    c = max(cx, cy)
    i = np.arange(Nh)[None, :]
    j = np.arange(Ny)[:, None]
    jp = np.minimum(j, Ny - j)
    sh = np.maximum(np.rint(i * c / cx), np.rint(jp * c / cy))
    return (i <= cx) & (jp <= cy) & (sh > c // 2**(k + 1)) & (sh <= c // 2**k)


def _series(result, g, C, xs, ys, d=None):
    """The ash load series of class g with coefficients C (rfft half plane)
    on the grid (xs[i], ys[j]) (m from the vent), as [j, i]; d = "x" or "y":
    its derivative (kg/m^2/m; the Nyquist cosines in that direction, whose
    derivative vanishes on the grid, are left out)."""
    from .core import fields as F
    q = F.quantity("ash_load")
    Cw, kx, ky, ny_row, ny_col = F._modes(C)
    out = np.zeros((len(ys), len(xs)))
    if Cw.size == 0:
        return out
    Wx, Wy = F.half_widths(result, g)
    tx, inx = F._theta(xs, Wx)
    ty, iny = F._theta(ys, Wy)
    if not inx.any() or not iny.any():
        return out
    if d == "x":
        Cw = Cw * (1j * kx * np.pi / Wx)[None, :]
        Cw[:, ny_col] = 0.0
    elif d == "y":
        Cw = Cw * (1j * ky * np.pi / Wy)[:, None]
        Cw[ny_row, :] = 0.0
    Ey = F._phase(ky, ty[iny], ny_row)
    Ex = F._phase(kx, tx[inx], ny_col)
    out[np.ix_(iny, inx)] = np.real((Ey @ Cw) @ Ex.T) * (F.factor(result, q, g) / (4.0 * np.pi**2))
    return out


class _ContourGrid:
    """The common grid over the min_load contour, and each class's load,
    gradient and last three octaves of modes there (recomputed when its grid
    changes).  With a region of interest, the box extent = (xmin, xmax,
    ymin, ymax) (m from the vent) or else the disc of radius
    solver.interest_radius = R > 0, only the contour inside it counts: the
    grid is clipped to the region's box (and a margin, so that the region
    does not touch its edge)."""

    def __init__(self, result, min_load, extent=None):
        from .core import fields as F
        q = F.quantity("ash_load")
        Ng = result.params.grains.bins
        box = F.default_box(result, q, list(range(Ng)), [None], min_load)
        self.ok = box is not None
        if not self.ok:
            return
        w, h = box[2] - box[0], box[3] - box[1]
        pad = 0.25 * max(w, h)
        box = (box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad)
        self.extent = None if extent is None else tuple(float(e) for e in extent)
        self.radius = 0.0 if self.extent is not None else float(result.params.solver.interest_radius)
        region = None
        if self.extent is not None:
            x0, x1, y0, y1 = self.extent
            m = 0.05 * max(x1 - x0, y1 - y0)
            region = (x0 - m, y0 - m, x1 + m, y1 + m)
        elif self.radius > 0:
            c = 1.05 * self.radius
            region = (-c, -c, c, c)
        if region is not None:
            box = (max(box[0], region[0]), max(box[1], region[1]), min(box[2], region[2]), min(box[3], region[3]))
            self.ok = box[0] < box[2] and box[1] < box[3]
            if not self.ok:
                return
        self.res = max(box[2] - box[0], box[3] - box[1]) / (CONTOUR_GRID_POINTS - 1)
        self.xs, self.ys = F.grid_axes(box, self.res)
        self.min_load = min_load
        self.cache = {}

    def fields(self, result, g):
        """(load, d/dx, d/dy, outermost octave, the one before, the one
        before that) of class g on the grid."""
        s = result.params.solver
        key = (g, int(s.grain_N_log2[g]), s.grain_dom_factor(g))
        if key not in self.cache:
            C = result.C0_FT[:, :, g]
            self.cache = {k: v for k, v in self.cache.items() if k[0] != g} | {key: (
                _series(result, g, C, self.xs, self.ys),
                _series(result, g, C, self.xs, self.ys, "x"),
                _series(result, g, C, self.xs, self.ys, "y"),
                *(_series(result, g, np.where(_band_mask(result, g, k), C, 0.0), self.xs, self.ys)
                  for k in range(3)))}
        return self.cache[key]

    def contour(self, result):
        """The grid nodes next to the contour (a boolean mask), |grad L|
        there (floored), and the area inside the contour."""
        Ng = result.params.grains.bins
        L = sum(self.fields(result, g)[0] for g in range(Ng))
        above = L >= self.min_load
        on = np.zeros_like(above)
        cx = above[:, 1:] != above[:, :-1]
        cy = above[1:, :] != above[:-1, :]
        on[:, 1:] |= cx
        on[:, :-1] |= cx
        on[1:, :] |= cy
        on[:-1, :] |= cy
        if self.extent is not None:
            X, Y = np.meshgrid(self.xs, self.ys)
            x0, x1, y0, y1 = self.extent
            inside = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
            on &= inside
            above &= inside
        elif self.radius > 0:
            disc = np.hypot(*np.meshgrid(self.xs, self.ys)) <= self.radius
            on &= disc
            above &= disc
        Gx = sum(self.fields(result, g)[1] for g in range(Ng))
        Gy = sum(self.fields(result, g)[2] for g in range(Ng))
        G = np.hypot(Gx, Gy)[on]
        if G.size:
            G = np.maximum(G, GRADIENT_FLOOR * np.median(G))
        return on, G, above.sum() * self.res**2


def _memory_GB(p, N_log2):
    """Memory of a result on a 2^N_log2 square grid (spectral and physical
    arrays at the ground and the output levels, every class)."""
    N = 2 ** N_log2
    Ng = p.grains.bins
    Nz = p.output.Nz
    spectral = 16.0 * N * (N // 2 + 1) * (Nz + 1) * Ng
    physical = 8.0 * N * N * (2 * Nz + 3) * Ng
    return (spectral + physical) / 1e9


def _class_to_widen(result, edge, err, error, gN, top, p, cover, max_N_log2, max_memory_GB):
    """The class whose domain to double, or None: while the edge loads sum
    to more than error, the class with the largest edge load among those
    whose edge load exceeds their estimated load error (a deposit, not the
    ringing of a coarse grid), that can take a grid twice as fine and, with
    an area of interest, whose domain does not already hold `cover` (the
    half-widths in x and y of where the modelled ash may land)."""
    if edge.sum() <= error:
        return None
    from .core import fields as F
    best = None
    for g in range(edge.size):
        if not edge[g] > err[g] or edge[g] <= 0.0:
            continue
        new = int(gN[g]) + 1
        if new > max_N_log2 or _memory_GB(p, max(top, new)) > max_memory_GB:
            continue
        if cover is not None:
            wx, wy = F.half_widths(result, g)
            if wx >= cover[0] and wy >= cover[1]:
                continue
        if best is None or edge[g] > edge[best]:
            best = g
    return best


def resolve_load(parameters, met_data, min_load, error=None, max_N_log2=11,
                 max_memory_GB=8.0, verbose=True, contour_tol=None,
                 contour_tol_rel=CONTOUR_TOL_REL, extent=None):
    """Solve with the horizontal resolution each grain class needs for the
    min_load contour (kg/m^2) of the total ground load to be resolved: to
    move by at most contour_tol (m) from that of the exact solution, with
    the load nowhere in error by more than error (kg/m^2), so that no
    spurious contour appears.

    Starts from the resolution of parameters (Nx_log2, Ny_log2 and any
    grain_N_log2) and doubles that of the grain class with the largest
    predicted contour shift (or, once the contour is resolved, the largest
    estimated load error), reusing the solved modes, until both are within
    tolerance.  See the module docstring for the estimates and their
    self-check.

    Doubles the domain (and grid) of a class whose deposit reaches the edge
    of its periodic domain (see the module docstring).  Warns
    (WrapAroundWarning) when the load on the edge of the domains still sums
    to more than error over the classes (a domain could not be doubled
    further): the deposit re-enters at the other side.  Stops and warns (ResolutionLimitWarning) when the class
    to refine would exceed 2^max_N_log2 or the result max_memory_GB.

    Args:
        parameters: Parameters (not changed).
        met_data: MetData.
        min_load: the contour (kg/m^2) to resolve: the smallest total load
            of interest.
        error: bound on the error of the total load anywhere (kg/m^2);
            default min_load / 2.
        max_N_log2: largest resolution (log2) for any class.
        max_memory_GB: largest memory for the result.
        verbose: what to print: True (the default), a few plain lines (each
            refinement and the verdict); "detail", also each estimate and
            self-check, and every class's estimates at the end (str of the
            LoadResolution); False, nothing but the warnings.
        contour_tol: allowed shift of the contour (m); default
            contour_tol_rel times the contour's size (the square root of the
            area inside it).
        contour_tol_rel: see contour_tol (default 0.005).
        extent: (xmin, xmax, ymin, ymax), m from the vent: only the contour
            inside this box counts (its size, tolerance and shift).  Default
            solver.interest_extent (the area of interest's box, which also
            cuts the emission) when set, else the disc of
            solver.interest_radius when set, else everywhere.

    Returns:
        (AshDisperseResult, LoadResolution)
    """
    if verbose not in (True, False, "detail"):
        raise ValueError(f"verbose must be True, False or 'detail', not {verbose!r}")
    detail = verbose == "detail"
    if min_load <= 0:
        raise ValueError("min_load must be > 0")
    if error is None:
        error = 0.5 * min_load
    if error <= 0:
        raise ValueError("error must be > 0")
    if contour_tol is not None and contour_tol <= 0:
        raise ValueError("contour_tol must be > 0")
    if contour_tol_rel <= 0:
        raise ValueError("contour_tol_rel must be > 0")
    if extent is None and parameters.solver.interest_extent.size == 4:
        extent = tuple(float(e) for e in parameters.solver.interest_extent)
    if extent is not None:
        extent = tuple(float(e) for e in extent)
        if len(extent) != 4 or not (extent[0] < extent[1] and extent[2] < extent[3]):
            raise ValueError("extent must be (xmin, xmax, ymin, ymax) with xmin < xmax and ymin < ymax")

    p = copy_parameters(parameters)
    Ng = p.grains.bins
    if p.solver.grain_N_log2.size == 0:
        gN = np.full(Ng, max(p.solver.Nx_log2, p.solver.Ny_log2), dtype=np.int64)
    else:
        gN = np.minimum(p.solver.grain_N_log2, max(p.solver.Nx_log2, p.solver.Ny_log2))
    top = int(gN.max())
    p.solver.Nx_log2 = top
    p.solver.Ny_log2 = top
    p.solver.set_grain_N_log2(gN.astype(np.int64))
    if p.solver.grain_dom_log2.size == 0:
        dom = np.zeros(Ng, dtype=np.int64)
    else:
        dom = np.array(p.solver.grain_dom_log2, dtype=np.int64)
    p.solver.set_grain_dom_log2(dom.copy())
    cover = interest_half_widths(p.solver)

    steps = 0
    limited = False
    scale = np.ones(Ng)
    checked = np.zeros(Ng, dtype=bool)     # classes whose estimate a refinement has checked
    prev = None     # class refined, its predicted shift, the contour nodes, |grad L| and its load there
    labels = class_labels(p.grains.diameter)
    change = _grids_label(gN, dom, labels)       # what the next line reports a solve with
    if verbose:
        aim = km(contour_tol) if contour_tol is not None else f"{100 * contour_tol_rel:g}% of its size"
        print(f"Resolving the {min_load:g} kg/m² load contour: to within {aim}, with the load within "
              f"{error:g} kg/m² everywhere", flush=True)
    with warnings.catch_warnings(), report_cuts_once(quiet=not verbose, detail=detail):
        # the estimates here replace the edge test of solve
        warnings.simplefilter("ignore", GrainResolutionWarning)
        result = solve(p, met_data)
        grid = _ContourGrid(result, min_load, extent)
        fresh = True        # a new solve: report it (once, however often the loop goes round without one)
        while True:
            err, band, edge, peak = _class_estimates(result)
            shift = np.zeros(Ng)
            note = None          # the self-check of the class just refined (detail)
            ratio_oct = np.full(Ng, np.nan)
            tol = np.inf
            size = 0.0
            if not grid.ok:
                grid = _ContourGrid(result, min_load, extent)
            if grid.ok:
                on, G, area = grid.contour(result)
                if on[0, :].any() or on[-1, :].any() or on[:, 0].any() or on[:, -1].any():
                    grid = _ContourGrid(result, min_load, extent)     # the contour has outgrown the grid
                    prev = None
                    on, G, area = grid.contour(result)
                size = float(np.sqrt(area))
                if on.any():
                    tol = contour_tol if contour_tol is not None else contour_tol_rel * size
                    if prev is not None:     # self-check of the class just refined
                        g, pred_g, on0, G0, before = prev
                        moved = float(np.max(np.abs(grid.fields(result, g)[0][on0] - before) / G0))
                        note = (f"    self-check: refining {labels[g]} moved the contour {km(moved)} "
                                f"(estimated: at most {km(pred_g)})")
                        if np.isfinite(pred_g) and moved > pred_g > 0.0:
                            scale[g] *= moved / pred_g
                        checked[g] = True
                    for g in range(Ng):
                        if err[g] == 0.0:
                            continue
                        ratio = err[g] / band[g] if band[g] > 0.0 else np.inf
                        fg = grid.fields(result, g)
                        b = np.abs(fg[3][on])
                        shift[g] = scale[g] * float(np.max(ratio * b / G)) if np.isfinite(ratio) else np.inf
                        # decay of the last three octaves at the contour
                        s0, s1, s2 = (float(np.max(np.abs(fg[k][on]) / G)) for k in (3, 4, 5))
                        if s0 == 0.0:
                            ratio_oct[g] = 0.0
                        elif s1 > 0.0 and s2 > 0.0:
                            ratio_oct[g] = max(s0 / s1, s1 / s2)
                else:
                    size = 0.0
            err = err * scale
            pred = float(shift.sum()) if np.all(np.isfinite(shift)) else np.inf
            if verbose and fresh:
                c = f"contour within {km(pred)}, " if np.isfinite(tol) else "no contour yet, "
                print(f"  {change}: {c}load within {load(err.sum())}", flush=True)
            if detail and fresh:
                c = f"contour shift {pred / 1e3:.2g} km (tolerance {tol / 1e3:.2g}), " if np.isfinite(tol) else ""
                print(f"    {c}load errors (kg/m²) " + ", ".join(f"{e:.2g}" for e in err))
                if note is not None:
                    print(note)
            fresh = False
            g = _class_to_widen(result, edge, err, error, gN, top, p, cover, max_N_log2, max_memory_GB)
            if g is not None:
                change = (f"{labels[g]} reached the edge of its domain ({load(edge[g])}): domain "
                          f"doubled, {grid_label(gN[g] + 1, dom[g] + 1)}")
                dom[g] += 1
                gN[g] += 1
                top = max(top, int(gN[g]))
                q = copy_parameters(p)
                q.solver.Nx_log2 = top
                q.solver.Ny_log2 = top
                q.solver.set_grain_N_log2(gN.astype(np.int64))
                q.solver.set_grain_dom_log2(dom.copy())
                result = refine(q, met_data, result)
                p = q
                prev = None          # the new modes are not a resolution check
                steps += 1
                fresh = True
                continue
            check = False
            if pred <= tol and err.sum() <= error:
                # check the estimate of each class that matters at the contour
                # by refining it once
                decays = ratio_oct <= DECAY_RATIO          # False for nan
                need = np.where(~checked & ~decays & (shift >= CHECK_FRACTION * tol), shift, 0.0)
                if not np.isfinite(tol) or not need.any():
                    break
                g = int(np.argmax(need))
                check = True
            else:
                g = int(np.argmax(shift)) if pred > tol else int(np.argmax(err))
            new = int(gN[g]) + 1
            new_top = max(top, new)
            if check and (new > max_N_log2 or _memory_GB(p, new_top) > max_memory_GB):
                checked[g] = True     # cannot check it: accept the estimate
                prev = None
                continue
            if new > max_N_log2 or _memory_GB(p, new_top) > max_memory_GB:
                if new > max_N_log2:
                    why, fix = (f"finer than {grid_label(max_N_log2)}, the largest allowed "
                                f"(max_N_log2 = {max_N_log2})"), "max_N_log2"
                else:
                    why, fix = (f"of {grid_label(new)}, which would take the result to "
                                f"{_memory_GB(p, new_top):.1f} GB (max_memory_GB = {max_memory_GB:g})"), \
                        "max_memory_GB"
                c = (f"the contour may be out by up to {km(pred)} (asked: {km(tol)}) and "
                     if np.isfinite(tol) else "")
                warn(
                    f"The {min_load:g} kg/m² contour is not fully resolved: {labels[g]} needs a grid {why}. "
                    f"As it is, {c}the load may be out by {load(err.sum())} (asked: {error:g} kg/m²). "
                    f"Raise {fix}, or accept the result.",
                    ResolutionLimitWarning)
                limited = True
                break
            prev = None
            if grid.ok and np.isfinite(tol):
                prev = (g, shift[g], on, G, grid.fields(result, g)[0][on])
            gN[g] = new
            top = new_top
            change = f"{grid_label(new, dom[g])} for {labels[g]}" + (" (checking its estimate)" if check else "")
            q = copy_parameters(p)
            q.solver.Nx_log2 = top
            q.solver.Ny_log2 = top
            q.solver.set_grain_N_log2(gN.astype(np.int64))
            q.solver.set_grain_dom_log2(dom.copy())
            result = refine(q, met_data, result)
            p = q
            steps += 1
            fresh = True

    wraps = edge.sum() > error
    if wraps:
        lines = [f"  {labels[k]}: {load(edge[k])} at the edge (peak {load(peak[k])})"
                 for k in np.argsort(-edge, kind="stable") if edge[k] > 0.0]
        warn(
            f"The deposit reaches the edge of the domain and wraps around to the other side: the load "
            f"at the edges sums to {load(edge.sum())}, more than the {error:g} kg/m² allowed"
            + (f", and more than min_load ({min_load:g} kg/m²), so the contour itself is cut"
               if edge.sum() >= min_load else "")
            + ". Raise domX and domY (or max_N_log2, if the domain could not be doubled further).\n"
            + "\n".join(lines[:5])
            + (f"\n  and {len(lines) - 5} more classes" if len(lines) > 5 else ""),
            WrapAroundWarning)

    result.resolved_load = float(min_load)
    info = LoadResolution(min_load=float(min_load), error=float(error),
                          contour_tol=float(tol) if np.isfinite(tol) else 0.0,
                          contour_shift=pred if np.isfinite(tol) else 0.0, contour_size=size,
                          grain_N_log2=gN.copy(), load_error=err, shift=shift, octave_ratio=ratio_oct,
                          estimate_scale=scale,
                          edge_load=edge, grain_dom_log2=dom.copy(), peak_load=peak,
                          resolved=bool(pred <= tol and err.sum() <= error), wraps=bool(wraps),
                          limited=limited, steps=steps,
                          diameter=np.array(p.grains.diameter, dtype=np.float64))
    if verbose:
        print(info if detail else info.summary(), flush=True)
    return result, info


def _grids_label(gN, dom, labels) -> str:
    """The grids of the first solve: "128 × 128 for every class", or their range."""
    keys = {(int(n), int(d)) for n, d in zip(gN, dom)}
    if len(keys) == 1:
        return f"{grid_label(*keys.pop())} for every class"
    return f"grids {grid_label(int(np.min(gN)))} to {grid_label(int(np.max(gN)))}"
