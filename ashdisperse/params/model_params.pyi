import numpy as np
from params import Parameters

class ModelParameters:
    SettlingScale: list[np.float64]
    Velocity_ratio: list[np.float64]
    xScale: list[np.float64]
    yScale: list[np.float64]
    Lx: list[np.float64]
    Ly: list[np.float64]
    cScale: list[np.float64]
    QScale: list[np.float64]
    Peclet_number: np.float64
    Diffusion_ratio: np.float64
    sigma_hat: list[np.float64]
    sigma_hat_scale: list[np.float64]
    emission_cut: np.ndarray  # float64, one per class; empty = none
    emission_gaps: np.ndarray  # float64 (class, gap, 2): (bottom, top) m of bands below the cut also dropped


    def __init__(self): ...

    def set_emission_cut(self, cut: np.ndarray) -> None: ...

    def emission_top(self, grain_i: int, upper: float) -> float: ...
    def set_emission_gaps(self, gaps: np.ndarray) -> None: ...
    def mask_gaps(self, grain_i: int, z: np.ndarray, fz: np.ndarray) -> None: ...
    def emission_ends(self, grain_i: int, lower: float, upper: float) -> tuple[np.ndarray, np.ndarray]: ...

    def from_params(self, params: Parameters, xScale: list[np.float64], yScale: list[np.float64]): ...

    def from_values(
        self,
        SettlingScale: np.float64,
        Velocity_ratio: np.float64,
        xScale: np.float64,
        yScale: np.float64,
        Lx: np.float64,
        Ly: np.float64,
        cScale: np.float64,
        QScale: np.float64,
        Peclet_number: np.float64,
        Diffusion_ratio: np.float64,
        sigma_hat: np.float64,
        sigma_hat_scale: np.float64,
    ): ...

    def from_lists(self,
        SettlingScale: list[np.float64], 
        Velocity_ratio: list[np.float64], 
        xScale: list[np.float64], 
        yScale: list[np.float64], 
        Lx: list[np.float64], 
        Ly: list[np.float64], 
        cScale: list[np.float64], 
        QScale: list[np.float64], 
        Peclet_number: np.float64, 
        Diffusion_ratio: np.float64, 
        sigma_hat: list[np.float64], 
        sigma_hat_scale: list[np.float64], 
    ): ...

    def _add_to_list(self,
        SettlingScale: np.float64,
        Velocity_ratio: np.float64,
        xScale: np.float64,
        yScale: np.float64,
        Lx: np.float64,
        Ly: np.float64,
        cScale: np.float64,
        QScale: np.float64,
        sigma_hat: np.float64,
        sigma_hat_scale: np.float64,
    ): ...

    def _empty_lists(self, N: int): ...
    
    def describe(self): ...