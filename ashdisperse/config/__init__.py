from .config import (get_chunk_size, get_max_threads, get_num_threads,
                     get_available_cpus,
                     get_threading_layer, set_chunk_size, set_default_threads,
                     set_num_threads, set_threading_layer)

import os as _os

from .config import _tbb_available

# tbb where numba can load it (not on arm64 Macs, for instance; elsewhere
# numba's own default: tbb, omp or workqueue, the first that loads), unless
# NUMBA_THREADING_LAYER chooses; numba's threads start at the first solve
# (or set_num_threads), so set_threading_layer works until then
if "NUMBA_THREADING_LAYER" not in _os.environ and _tbb_available():
    set_threading_layer(thread_layer='tbb')
