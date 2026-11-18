#!/usr/bin/env bash
# An ensemble over met times with the Fortran code, combined into exceedance
# probabilities in Python: the pattern of a hazard study on a cluster, where
# each member is a separate job.
#
#   cd examples
#   ASHDISPERSE=/path/to/ashdisperse_fortran/ashdisperse ./fortran_ensemble.sh
#
# Each member runs hekla.toml at one met time of the example file (the
# command-line options override its [met] and [run] settings), resolves the
# 0.1 kg/m^2 contour and writes only its total load on the shared 1 km grid
# (--raster, --no-spectral).  On a cluster, run the loop body as an array job.
set -euo pipefail
cd "$(dirname "$0")"
EXE=${ASHDISPERSE:-ashdisperse}
mkdir -p out/fortran_members

n=0
for day in 01 02 03 04 05 06 07; do
  for hour in 00 12; do
    n=$((n + 1))
    name=$(printf 'm%03d' "$n")
    "$EXE" hekla.toml -d "2024-05-$day $hour:00" --min-load 0.1 --no-timer \
      --raster "out/fortran_members/$name.nc" --no-spectral > "out/fortran_members/$name.log"
    echo "member $name: 2024-05-$day $hour:00"
  done
done

python - <<'EOF'
import glob

import ashdisperse as ad

files = sorted(glob.glob("out/fortran_members/m*.nc"))
ras = ad.combine_rasters(files)                  # ash_load(member, y, x)
ad.write_raster("out/fortran_ensemble_load.nc", ras)
P = ad.exceedance(ras, [0.1, 1.0, 10.0])
P.to_netcdf("out/fortran_ensemble_exceedance.nc")
print(f"{len(files)} members -> out/fortran_ensemble_exceedance.nc")
for level in P.level.values:
    area = float((P.sel(level=level) >= 0.5).sum()) * 1.0     # 1 km^2 cells
    print(f"  P(load >= {level:g} kg/m^2) >= 0.5 over {area:.0f} km^2")
EOF
