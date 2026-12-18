# Numerical method

## The model

For each grain class, the concentration $C(x, y, z)$ satisfies the steady
advection–diffusion–sedimentation equation

$$
U(z)\,\frac{\partial C}{\partial x} + V(z)\,\frac{\partial C}{\partial y}
- \frac{\partial}{\partial z}\left(W_s(z)\, C\right)
= \kappa_h \nabla_h^2 C + \frac{\partial}{\partial z}\left(\kappa_v(z)\,\frac{\partial C}{\partial z}\right) + S(x, y, z).
$$

The terms are:

- $U$, $V$: the wind profile;
- $W_s$: the settling speed of the class (White's drag law in the local
  air);
- $\kappa_h$, $\kappa_v$: the diffusivities;
- $S$: a Gaussian source in the horizontal, with the class's emission
  profile (Suzuki or uniform) in the vertical.

There is no flux through the ground except the settling flux. The ash load
is that flux times the duration.

The model assumes horizontally uniform, steady winds over flat ground. It
is suited to proximal and medial deposits, not to long-range transport.

### Grid north

x and y are along the axes of the vent's UTM zone. Met data give winds to
true east and true north. On the central meridian of the zone the two norths
are the same; elsewhere they differ by the angle a, with

$$\tan a = \tan(\lambda - \lambda_0) \sin\phi,$$

where λ and φ are the vent's longitude and latitude and λ₀ is the central
meridian. This is 0.9° at Ruapehu, 1.2° at Hekla, and at most 3°. The solver
turns the winds by this angle, to

$$(u \cos a - v \sin a,\; u \sin a + v \cos a).$$

The met data themselves are not changed. `result.grid_north` is the angle, in
degrees; it is 0 for results of older versions, which did not turn the winds.

The model is on a flat plane, so places more than about 1000 km from the vent
are still some kilometres out.

## Horizontal: Fourier modes

Each class is solved on its own periodic domain. The domain is sized from
its dispersal distance, which comes from the advected settling trajectory
from the plume top (RK4 in 10 m steps). The domain's half-width is
`domX`, `domY` times that distance.

A Fourier transform in x and y turns the equation into one ordinary
differential equation in z for each mode $(k_x, k_y)$.

The modes are solved shell by shell, $\max(|i|, |j|) = s$, from the axes
outwards. A class stops after `fft_window` consecutive shells whose largest
coefficient is below `fft_tol` times its largest. That largest coefficient
is the mean mode, as the concentration is not negative.

Every solve reports classes whose spectrum is still above `fft_tol` on the
edge of their grid: `grain_cutoff(result)` and `GrainResolutionWarning`.
Their results are accurate only to about that fraction.

## Vertical: Chebyshev spectral elements

The vertical ODE of each mode is solved with Chebyshev series on
elements.

The domain below the plume top, $[0, H]$, is split into elements:

- layers of `element_factor` settling-diffusion lengths
  ($\kappa_v / W_s$) at the ground and below the plume top, where the
  solution has boundary layers;
- breakpoints at the ends of the emission profile when they lie inside the
  plume (the source is not smooth there);
- breakpoints on the partition of the met data, which keeps each element's
  coefficients smooth.

Elements longer than `element_split` settling-diffusion lengths are split
further. The elements are joined by continuity of the concentration and its
flux. This gives a tridiagonal system for the interface values.

Above the plume top the concentration decays. For the mean mode it decays
as $e^{-I(z)}$, with $I(z) = \int_H^z W_s / \kappa_v \, dz'$. Each grain
class has elements above the plume top up to $z_m$, where
$I = \log(1/\epsilon) + 2$, or up to `z_top` (at least $1.5H$) if that is
lower. The elements break at $I = 5$, and at the points of a partition of
the met data above the plume top (as below it, see below). Above $z_m$ the
profiles are held at their values at $z_m$. Each mode then has an exact
solution above $z_m$, $C(z_m)\, e^{\lambda (z - z_m)}$, where $\lambda$ is the
decaying root of its equation there. The column's top condition is
$C' = \lambda C$. For the mean mode this is the no-flux condition, so mass
is conserved.

Each element climbs a ladder of sizes $N = 2^n$, from `minN_log2` (or the
element floor) to `maxN_log2`. It stops when the Chebyshev series has
converged to `epsilon` (Trefethen's *standardChop*). Above the plume top
the test is relative to the mode's largest value below the plume top, not
the element's own, which is tiny near the top of the column. Modes that do
not converge at the largest size are reported (`SolverConvergenceWarning`),
and use that size's solution.

### Solving an element

`[solver] banded` chooses between two ways of solving the equations on an
element. Both use the same elements and the same fits of the met data.

- **Banded** (`true`, the default): the ultraspherical method of Olver and
  Townsend. With met profiles of degree $m$ on an element, its $N$ equations
  have $2m + 7$ diagonals, so the solve takes a time proportional to $N$.
  Eight modes are solved at once, with the processor's vector instructions.
- **Collocation** (`false`): the equations hold at the $N$ Chebyshev points.
  The matrix is dense, and the solve takes a time proportional to $N^3$.

The banded solver tests convergence at a tenth of `epsilon`, as its
coefficients are less accurate than collocation's at the same $N$. An
element with profiles of degree $m$ starts at $N \ge 4\,m$.

A mode's solution doesn't depend on the others in its batch, or on the
number of threads.

### Met profiles

The met data are linear between their levels. The lower domain is
partitioned at every met level below the plume top, so on each piece the
winds are linear, and exact. The lowest level is not a boundary: below it
the profiles continue the line of the first interval.

A profile with more than 64 levels below the plume top is *dense*, as
radiosondes and model levels can be, and is not split at every level.
Pressure-level data never are: ERA5 has 37 levels in all, GFS 41 and
MERRA-2 42.

On each piece, the profiles interpolated on it are within `met_fit_tol` of
the data:

- the winds relative to their scale;
- the settling speeds relative to themselves;
- a `Kappa_v` profile relative to itself.

A `Kappa_v` profile adds candidate boundaries. A given profile adds its
points, where it has kinks. A `Kappa_v_model` adds:

- the K-profile's kinks (0.1 `blh`, `blh`, and z = L when stable);
- where the K-profile and the local closure cross;
- points towards the ground, at 0.1 `blh`/4^k.

The K-profile is curved next to the ground: its velocity scale vanishes
a little below it (2.6 m below for the Hekla case).

The mean of each fit's errors over its piece, with their signs, must also
be within a tenth of `met_fit_tol`. Each piece uses the smallest
interpolant (2, 3, 5, 9, ... `met_cheb_N` points) that meets both.

`met_partition` is how the pieces are chosen:

- `"cost"` takes the pieces that the banded solver solves in the least
  time. Several pieces of low degree can cost less than one of high degree.
- `"bisect"` splits a piece at the met level (or `Kappa_v` point) nearest
  its middle, until at most `met_cheb_N` points are enough.
- `"auto"`, the default, is `"cost"` with `banded`, else `"bisect"`.

`met_fit_tol` bounds the fits, not the solution. What moves the deposit is
the part of a fit's error that has one sign over its piece, and the fits
of least degree have the most:

- the 2-point fit (a chord) of the settling speed, which is convex in z,
  lies above it everywhere;
- a low-degree fit across a met level smooths its kink.

The default, `met_fit_tol = 0`, is automatic:

- 100 `epsilon`, so 1e-6 at the default `epsilon`;
- at least 1e-4 for a dense profile;
- if the profiles would need more than 128 pieces, loosened tenfold, up to
  1e-3, with a warning. Winds rounded to 1 knot, as radiosondes report
  them, can need this.

The result records the tolerance used (`result.params.solver.met_fit_tol`).
On Hekla (ERA5, 20 levels below a 10 km plume) the ground loads are then
within `epsilon` of those that use the data themselves. At 1e-4, the
earlier default, they were up to 2.5e-5 from them.

The column above the plume top, to the highest class's $z_m$, has its own
partition. It is built the same way, from the met levels between the
plume top and $z_m$, and with the same tolerance. If it would need more
than 96 pieces, an automatic tolerance is loosened, with a warning.

## Resolving a load contour: `resolve_load`

A hazard map needs the contour of a load (say 0.1 kg/m²) in the right
place, not every class at the same resolution. Fine classes spread widely
and need fine grids; coarse classes fall near the vent.

`resolve_load(params, met, min_load, error=None, contour_tol=None, ...)`
chooses each class's resolution:

- **What must hold.** The `min_load` contour of the total load must move by
  at most `contour_tol` from that of the exact solution. The default
  `contour_tol` is 0.5% of the contour's size, the square root of its area.
  The load must nowhere be in error by more than `error` (default
  `min_load`/2), so that no spurious contour appears.
- **How the error is estimated.** Each Fourier coefficient is exact for its
  mode, so a grid's error is the sum of the modes it leaves out. That sum is
  estimated from the decay of the outer shells, with a safety factor of 3. A
  load error $dL$ at the contour moves it by $dL/|\nabla L|$, with the load
  and its gradient evaluated exactly from the series.
- **How the grids are refined.** The class with the largest predicted shift
  is doubled, reusing its solved modes (`refine`), until both conditions
  hold.
- **Self-checks.** Each refinement measures how far the new modes move the
  contour, and scales the class's estimate up if it was too low. A class
  that matters at the contour is refined at least once, unless its decay is
  established.
- **When the domain is too small.** A class whose deposit reaches the edge
  of its domain (the load there above its estimated error, and the edge
  loads of all the classes above `error`) would be cut there, and the ash
  beyond would wrap around to the other side. Its domain is doubled in x
  and y, with its grid, so that its resolution is kept. Every mode already
  solved is reused: the mode $(i, j)$ becomes $(2i, 2j)$, as a mode's
  solution depends only on its physical wavenumber. With an area of
  interest a domain is not doubled once it holds everywhere the modelled
  ash is sent: the padded `interest_extent` box, or 1.5 `interest_radius`. A warning says
  when the deposit still wraps around (the grid limit was reached); raise
  `domX`, `domY` then.

It prints what it does in a few plain lines, naming the classes by diameter:

```text
Resolving the 0.1 kg/m² load contour: to within 0.5% of its size, with the load within 0.05 kg/m² everywhere
 Area of interest: within 300 km of the vent. 34% of the erupted mass lands more than 450 km away and is not modelled (30 µm and 72 µm).
  128 × 128 for every class: contour within 390 m, load within 0.018 kg/m²
  256 × 256 for 72 µm: contour within 160 m, load within 0.0071 kg/m²
  256 × 256 for 30 µm (checking its estimate): contour within 80 m, load within 0.0034 kg/m²
  256 × 256 for 173 µm (checking its estimate): contour within 27 m, load within 0.0018 kg/m²
Resolved after 3 refinements: the 0.1 kg/m² contour (about 69 km across) is within 27 m, and the load within 0.0018 kg/m², of the exact solution.
  Grids: 128 × 128 for 416 µm and 1 mm; 256 × 256 for the rest.
```

`verbose="detail"` adds each estimate and self-check, and every class's
estimates at the end; `verbose=False` prints only the warnings. The
returned `LoadResolution` holds every estimate (`print(info)` lists them).

On a Hekla case (ERA5, 2026-01-01; 0.1 kg/m² from 64²), `resolve_load`
chose grids of 2^6 to 2^9 and took 42 s in Fortran. A uniform 512² grid,
which is what one would otherwise run, took 88 s. Python and Fortran choose
the same grids.

## Area of interest

`[solver] interest_radius` limits the model to the area of interest. Each
class's emission is cut at the height above which its ash lands beyond 1.5
times the radius, found from its advected settling trajectory. The deposit
then holds exactly the mass emitted below the cut, and the printout gives
the fraction dropped.

Without an area of interest, `solve` notes the classes whose ash travels
more than 1,000 km, for example "6 classes (8.2 to 39 µm) travel more than
1,000 km (up to about 1,100 km)". Each class's domain spans the distance its
ash travels, so these classes need large domains, and a grid of a given
size resolves them coarsely; `resolve_load` refines them, at the cost of
large grids. Most of their ash lands far from the area a hazard map
covers: an area of interest leaves it out, and keeps their domains and
grids small.

When the wind turns with height, ash released above the cut can land back
inside. That emission is kept in bands: the release heights landing outside
are cut out as gaps below the top of the highest release landing inside
(`ModelParameters.emission_cut`, `emission_gaps`). A band landing back
inside is kept only if it holds at least 0.1% of its class's mass
(`EMISSION_BAND_MIN`), with at most 8 gaps per class (`MAX_EMISSION_GAPS`);
a warning gives the mass dropped so. The source is zeroed in the gaps, and
the vertical elements break at their ends. `cut_fraction(params, j)` gives
the fraction of class j's mass that is not modelled. On a Merapi VEI 4
member (Met3160), where the finest class's ash released at 9-10 km lands
outside the box, the area above 1.4 kg/m² grew from 39,300 km² with a
single cut at 9 km to 68,000 km² with the bands. Without returning ash the
bands are the single cut.

The cut and gaps follow the advected trajectories, so diffusion could carry
some of the dropped ash back into the box. The padding is the margin for
that. To check a case, solve it again with no area of interest (the whole
emission), resolving the contour inside the same box, and compare the loads
there:

```python
import ashdisperse as ad

box = list(params.solver.interest_extent)
full = ad.copy_parameters(params)
ad.update_parameters(full, interest_radius=0.0, interest_extent=[])
r_box, _ = ad.resolve_load(params, met, 1.0, error=0.1)
r_full, _ = ad.resolve_load(full, met, 1.0, error=0.1, extent=box)
ras = ad.raster([r_box, r_full], resolution=1000.0, extent=box)
L = ras.ash_load.values
print(f"mass missed in the box: {100 * (1 - L[0].sum() / L[1].sum()):.3f}%, "
      f"largest under-estimate: {(L[1] - L[0]).max():.3g} kg/m2")
```

Use a load error (`error`) well below the loads of interest, so that the
solvers' own errors do not hide the difference. The full solve is slower for
fine grains, whose domains are then sized from the plume top. On four Sunda
VEI 4 members (Merapi with gaps of 9-10, 4.6-14 and 12-22 km; Suoh with 95% of
its finest class cut and no gap; contour 1.4 kg/m², error 0.1 kg/m²), the
bands missed at most 0.016% of the mass in the box and under-estimated the
load by at most 0.006 kg/m². The area above 1.4 kg/m² changed by at most
2 km², and that above 1 kg/m² by at most 0.3%. At most 0.45% of the dropped
ash lands in the box. On the Iceland box of
`examples/hekla_source_ensemble.toml` the snippet gives 0.004% and
0.0016 kg/m².

`[solver] interest_extent = [xmin, xmax, ymin, ymax]` (m from the vent) makes
the area of interest a box instead, such as the extent of the rasters
that will be made from the result. The emission is then cut where the ash
lands outside the box padded on every side by half the distance of its
furthest corner from the vent (the margin a disc of that radius would
have), and `resolve_load` resolves the contour inside the box only. The
rasters' extent defaults to the box.

Fine classes, whose domains would otherwise span thousands of km, then
need far coarser grids. On Hekla (contour 0.1 kg/m², `contour_tol`
250 m, Python, 8 threads), `resolve_load` took 42 s with a 300 km radius,
against 630 s without one. The contour inside the radius stayed within
49 m of the full solution's.

## Rasters

`ad.raster` evaluates each class's Fourier series exactly at the nodes of
a shared grid (`ashdisperse.core.fields`). It sums the classes for each
member. The nodes are multiples of the resolution, so the vent is a node.
Members solved on different grids therefore share one raster at any
resolution.

## References

- Trefethen, L. N. (2013), *Approximation Theory and Approximation
  Practice*, SIAM; Aurentz, J. L. and Trefethen, L. N. (2017), Chopping a
  Chebyshev series, *ACM TOMS* 43(4).
- Olver, S. and Townsend, A. (2013), A fast and well-conditioned spectral
  method, *SIAM Review* 55(3), 462–489.
- Suzuki, T. (1983), A theoretical model for dispersion of tephra, in *Arc
  Volcanism: Physics and Tectonics*, Terra Scientific.
- Troen, I. and Mahrt, L. (1986), *Boundary-Layer Meteorology* 37, 129–148;
  Holtslag, A. A. M. and Boville, B. A. (1993), *J. Climate* 6, 1825–1842;
  Louis, J.-F. (1979), *Boundary-Layer Meteorology* 17, 187–202.
