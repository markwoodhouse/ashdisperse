"""An ensemble of AshDisperse runs and its exceedance probabilities: Hekla,
with the met time and the diffusivities drawn at random for each member.

    cd examples
    python ensemble.py               # 8 members (about 10 minutes)
    python ensemble.py --members 28  # one per met time in the file

Each member is solved with resolve_load, which picks each grain class's
grid for the 0.1 kg/m^2 contour, so members end on different grids.  Their
total loads are evaluated on one shared 1 km grid (ad.raster: the exact
Fourier series at its nodes) and combined into the probability that the load
reaches 0.1, 1 and 10 kg/m^2 (ad.exceedance).  Writes out/ensemble_*.

The same steps make hazard maps from any set of runs, for example from the
Fortran code's raster files (ad.load_raster) of runs on a cluster.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt    # noqa: E402
import numpy as np                 # noqa: E402
import xarray as xr                # noqa: E402

import ashdisperse as ad           # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "out"
MET_FILE = HERE / "data" / "hekla_era5_202405.nc"
LEVELS = [0.1, 1.0, 10.0]          # kg/m^2

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--members", type=int, default=8)
parser.add_argument("--seed", type=int, default=1)
args = parser.parse_args()
OUT.mkdir(exist_ok=True)

base = ad.load_parameters(HERE / "hekla.toml")
rng = np.random.default_rng(args.seed)

# the met times in the file (every 6 hours), drawn without replacement
times = xr.open_dataset(MET_FILE).valid_time.values
picks = rng.choice(times.size, size=min(args.members, times.size), replace=False)

results = []
for m, i in enumerate(sorted(picks)):
    when = times[i].astype("datetime64[s]").item()        # a datetime
    params = ad.copy_parameters(base)
    # log-uniform diffusivities: Kappa_h in [50, 500], Kappa_v in [1, 50] m^2/s
    Kh = float(np.exp(rng.uniform(np.log(50.0), np.log(500.0))))
    Kv = float(np.exp(rng.uniform(np.log(1.0), np.log(50.0))))
    ad.update_parameters(params, Kappa_h=Kh, Kappa_v=Kv)
    met = ad.set_met(params, source="local", met_filename=str(MET_FILE), datetime=when, quiet=True)
    print(f"member {m + 1}: {when:%Y-%m-%d %H:%M}, Kappa_h {Kh:.0f}, Kappa_v {Kv:.1f} m^2/s")
    result, _ = ad.resolve_load(params, met, min_load=0.1)
    results.append(result)

# every member's total load on one 1 km grid over the area of interest
ras = ad.raster(results, resolution=1000.0)
ad.write_raster(str(OUT / "ensemble_load.nc"), ras)

# the probability that the load reaches each level
P = ad.exceedance(ras, LEVELS)
P.to_netcdf(OUT / "ensemble_exceedance.nc")

fig, axes = plt.subplots(1, len(LEVELS), figsize=(4.2 * len(LEVELS), 4.5), sharey=True,
                         layout="constrained")
for ax, level in zip(axes, LEVELS):
    pl = P.sel(level=level)
    cs = ax.contourf(P.x / 1e3, P.y / 1e3, pl, levels=np.linspace(0.05, 1.0, 20), cmap="magma_r",
                     extend="neither")
    ax.plot(0, 0, "k^")
    ax.set_title(f"P(load >= {level:g} kg/m$^2$)")
    ax.set_xlabel("km east of the vent")
    ax.set_aspect("equal")
axes[0].set_ylabel("km north of the vent")
fig.colorbar(cs, ax=axes, label="probability", shrink=0.8)
fig.suptitle(f"Hekla, {len(results)} members")
fig.savefig(OUT / "ensemble_exceedance.png", dpi=150)
print("wrote", OUT / "ensemble_load.nc", OUT / "ensemble_exceedance.nc", OUT / "ensemble_exceedance.png")
