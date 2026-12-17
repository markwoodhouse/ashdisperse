import numpy as np
from numba import float64, int64

from ..records import record

output_spec = {}
output_spec["start"] = float64  # start altitude
output_spec["stop"] = float64  # stop altitude
output_spec["step"] = float64  # step altitude
output_spec["altitudes"] = float64[::1]  # Output altitudes
output_spec["Nz"] = int64  # number of output altitudes


@record(output_spec)
class OutputParameters:
    def __init__(self, start=0, stop=40e3, step=1e3):

        self.start = np.float64(start)
        self.stop = np.float64(stop)
        self.step = np.float64(step)

        self.set_altitudes()

    def validate(self):
        if self.start<0:
            raise ValueError("In OutputParameters, start must be positive")
        if self.stop<self.start:
            raise ValueError("In OutputParameters, stop must be larger than start")
        if self.step<0:
            raise ValueError("In OutputParameters, step must be >= 0")
        if self.step==0 and self.stop>self.start:
            raise ValueError("In OutputParameters, step must be > 0 when stop > start")
        return 1
        

    def set_altitudes(self):
        """The heights start, start + step, ... below stop, and then stop
        itself, whether or not it is a whole number of steps from start;
        start = stop is that one height (as the Fortran set_altitudes)."""
        if self.stop == self.start:
            self.altitudes = np.asarray([self.start], dtype=np.float64)
        else:
            if not self.step > 0:
                raise ValueError("In OutputParameters, step must be > 0 when stop > start")
            # n heights below stop (1e-9: rounding of a whole number of steps)
            n = max(1, int(np.ceil((self.stop - self.start) / self.step - 1e-9)))
            self.altitudes = np.append(self.start + np.arange(n) * self.step, self.stop)
        self.Nz = len(self.altitudes)

    def describe(self):
        print("Output parameters for AshDisperse")
        print("  Altitudes (m): ")
        for z in self.altitudes:
            print("    ", z)
        print("********************")


# pylint: disable=E1101
OutputParameters_type = OutputParameters._numba_type_

def _output_dict(p):
        return {
            "start": float(p.start),
            "stop": float(p.stop),
            "step": float(p.step),
        }

def _output_params_equal(p1: OutputParameters, p2: OutputParameters) -> bool:
    test = (
        (p1.start == p2.start) and
        (p1.stop == p2.stop) and
        (p1.step == p2.step)
    )
    return test