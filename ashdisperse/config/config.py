import os

import numba as nb
from threadpoolctl import threadpool_limits

from ..warn import warn

_chunk_size = 8
_threads_chosen = False   # set_num_threads or set_default_threads was called

def _tbb_available() -> bool:
    """Whether numba's tbb threading layer can be loaded.

    Loading the layer's library does not start numba's threads.  numba's
    macOS arm64 builds have no tbb layer, and the tbb package is installed
    only on x86_64 (pyproject.toml).
    """
    # numba checks the tbb library's version before it loads the layer; the
    # check is private, so it is skipped if numba no longer has it
    try:
        from numba.np.ufunc.parallel import _check_tbb_version_compatible
    except ImportError:
        _check_tbb_version_compatible = None
    if _check_tbb_version_compatible is not None:
        try:
            _check_tbb_version_compatible()
        except ImportError:
            return False
    try:
        from numba.np.ufunc import tbbpool  # noqa: F401
    except ImportError:
        return False
    return True


def get_threading_layer() -> str:
    """
    Get the numba threading layer

    :return: threading layer used by numba
    :rtype: str

    :example:
        >>> ashdisperse.config.get_theading_layer()
        >>> "omp"

    """

    return nb.config.THREADING_LAYER


def set_threading_layer(thread_layer: str="tbb") -> None:
    """
    Set the numba threading layer

    :param thread_layer: threading layer selected from "tbb", "omp" and "workqueue", defaults to "tbb"
    :type thread_layer: str, optional
    :raises ValueError: if thread_layer not one of "tbb", "omp" or "workqueue"

    :example:
        >>> ashdisperse.config.set_threading_layer("omp")
        >>> ashdisperse.config.get_threading_layer()
        >>> "omp"
    """

    thread_layers = ["tbb", "omp", "workqueue"]

    if thread_layer not in thread_layers:
        raise ValueError("Invalid thread layer. Expected one of: %s" % thread_layers)

    nb.config.THREADING_LAYER = thread_layer
    return


def get_max_threads() -> int:
    """
    Get the maximum number of threads available on the system

    :return: maximum number of threads
    :rtype: int

    :example:
        >>> ashdisperse.config.get_max_threads()
        >>> 8
    """

    cpu_count = os.cpu_count()
    if cpu_count:
        return cpu_count
    else:
        return 1


def get_num_threads() -> int:
    """
    Get the number of threads available for computation.

    This function retrieves the number of threads that can be used, typically for parallel processing,
    by calling the underlying `numba.get_num_threads()` function.

    :return: The number of available threads for parallel processing.
    :rtype: int

    :example:
        >>> ashdisperse.config.get_num_threads()
        >>> 4
    """
    return nb.get_num_threads()


def set_num_threads(n):
    """
    Set the number of threads to be used for computation, ensuring it does not exceed the maximum recommended threads.
    If more threads are requested than there are, all of them are used, with a warning.

    These are numba's threads, which solve the Fourier modes in parallel. The
    linear algebra library (OpenBLAS or MKL) has one thread during a solve,
    whatever it has otherwise.

    :param n: The desired number of threads to use for computation.
    :type n: int

    :example:
        >>> ashdisperse.config.set_num_threads(6)
        >>> ashdisperse.config.get_num_threads()
        >>> 6

    """
    global _threads_chosen
    _threads_chosen = True
    # numba starts at most NUMBA_NUM_THREADS threads
    max_threads = min(get_max_threads(), nb.config.NUMBA_NUM_THREADS)
    if n > max_threads:
        warn(f"{n} threads requested but only {max_threads} available: using {max_threads}.")
        nb.set_num_threads(max_threads)
    else:
        nb.set_num_threads(n)


def get_available_cpus() -> int:
    """
    Get the number of logical CPUs this process may run on.

    Uses the CPU affinity of the process where available, otherwise
    os.cpu_count().

    :return: number of logical CPUs (at least 1)
    :rtype: int
    """
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return get_max_threads()


def set_default_threads(n=None):
    """
    Set the default number of threads for processing.

    :param n: Number of threads to set. If None, uses every logical CPU
              available to the process (capped by NUMBA_NUM_THREADS).
              Hyperthreads speed the solver up by 15-20% on a
              4-core/8-thread Xeon, so they are used by default.
    :type n: int or None, optional

    :example:
        >>> ashdisperse.config.set_default_threads()      # 8 on a 4-core/8-thread CPU
        >>> ashdisperse.config.get_num_threads()
        >>> 8

        >>> ashdisperse.config.set_default_threads(4)     # Sets threads to 4
        >>> ashdisperse.config.get_num_threads()
        >>> 4
    """

    global _threads_chosen
    _threads_chosen = True
    if n is None:
        nb.set_num_threads(min(get_available_cpus(), nb.config.NUMBA_NUM_THREADS))
    else:
        set_num_threads(n)
    return

def ensure_threads() -> None:
    """Set the default number of threads (set_default_threads) unless the
    number has been set; called by solve.  Setting it starts numba's
    threads, which fixes the threading layer, so it is not done on import."""
    if not _threads_chosen:
        set_default_threads()


def one_blas_thread():
    """A context in which the BLAS libraries loaded (OpenBLAS, MKL) use one
    thread; their numbers of threads are restored after it.  Each of numba's
    threads calls BLAS in a solve, and with more threads in each call they
    wait for each other: a solve by collocation then takes minutes instead
    of seconds."""
    return threadpool_limits(limits=1, user_api="blas")


def get_chunk_size() -> int:
    """
    Get the current chunk size used for processing.

    This function retrieves the value of the internal variable `_chunk_size`,
    which determines the number of Fourier modes a thread takes at a time in
    the collocation solver (`[solver] banded = false`).  The banded solver's
    threads take one batch of 8 modes at a time.

    :return: The chunk size.
    :rtype: int

    :example:
        >>> ashdisperse.config.get_chunk_size()
        >>> 8
    """
    return _chunk_size

def set_chunk_size(n: int=8) -> None:
    """
    Set the global chunk size used for processing.

    :param n: The desired chunk size. Must be a positive integer. Defaults to 8.
    :type n: int, optional

    Example:
        >>> ashdisperse.config.set_chunk_size(16)  # Sets the chunk size to 16
        >>> ashdisperse.config.get_chunk_size()
        >>> 16
    """
    global _chunk_size
    _chunk_size = n
    return