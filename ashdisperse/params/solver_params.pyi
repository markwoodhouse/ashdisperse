import numpy as np
from numpy.typing import NDArray

class SolverParameters:
    meps: float
    domX: float
    domY: float
    minN_log2: float
    maxN_log2: float
    Nx_log2: float
    Ny_log2: float
    epsilon: float
    plateau_factor: float
    fft_tol: float
    met_cheb_N: int
    z_top: float
    upper_map_factor: float
    element_factor: float
    emission_breakpoints: bool
    met_elements: bool
    met_fit_tol: float
    grain_N_log2: NDArray[np.int64]

    def __init__(
        self,
        domX: float=1.5,
        domY: float=1.5,
        minN_log2: float=4,
        maxN_log2: float=8,
        Nx_log2: float=8,
        Ny_log2: float=8,
        epsilon: float=1e-8,
        plateau_factor: float=10.0,
        fft_tol: float=1e-10,
        met_cheb_N: int=33,
        z_top: float=50e3,
        upper_map_factor: float=10.0,
        element_factor: float=30.0,
        upper_map_exponential: bool=True,
        emission_breakpoints: bool=True,
        fft_window: int=4,
        met_elements: bool=True,
        met_fit_tol: float=1e-4,
    ): ...

    def validate(self) -> int: ...

    @property
    def Nx(self) -> int: ...
    
    @property
    def Ny(self) -> int: ...

    @property
    def minN(self) -> int: ...
    
    @property
    def maxN(self) -> int: ...
    
    @property
    def chebIts(self) -> int: ...

    def set_grain_N_log2(self, n_log2: list[int]) -> None: ...

    def grain_Nx(self, grain_i: int) -> int: ...

    def grain_Ny(self, grain_i: int) -> int: ...

    def describe(self): ...