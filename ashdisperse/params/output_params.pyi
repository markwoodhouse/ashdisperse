import numpy as np
from numpy.typing import NDArray

class OutputParameters:
    start: float  # start altitude
    stop: float  # stop altitude
    step: float  # step altitude
    altitudes: NDArray[np.float64]  # Output altitudes
    Nz: int  # number of output altitudes

    def __init__(self, start: float, stop: float, step: float): ...

    def validate(self) -> int: ...

    def set_altitudes(self): ...

    def describe(self): ...
