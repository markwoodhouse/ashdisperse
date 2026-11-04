import numpy as np

class PhysicalParameters:
    Kappa_h: float
    Kappa_v: float
    g: float
    mu: float
    Kappa_v_z: np.ndarray
    Kappa_v_factor: np.ndarray
    Kappa_v_model: str
    blh: float
    u_star: float
    heat_flux: float
    mixing_length: float
    stable_tail: str

    def __init__(self, Kappa_h: float=100, Kappa_v: float=10, g: float=9.81, mu: float=18.5e-6): ...

    def set_Kappa_v_profile(self, z: np.ndarray, factor: np.ndarray) -> None: ...

    def has_Kappa_v_profile(self) -> bool: ...

    def Kappa_v_shape(self, z: np.ndarray) -> np.ndarray: ...

    def set_Kappa_v_model(self, model: str, blh: float=0.0, u_star: float=0.0,
                          heat_flux: float=0.0, mixing_length: float=150.0,
                          stable_tail: str="long") -> None: ...

    def validate(self) -> int: ...
        
    def describe(self): ...

    