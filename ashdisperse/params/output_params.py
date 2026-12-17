import numpy as np
from numba import float64, int64

from ..records import record

output_spec = {}
output_spec["start"] = float64  # start altitude
output_spec["stop"] = float64  # stop altitude
output_spec["step"] = float64  # step altitude
output_spec["altitudes"] = float64[::1]  # Output altitudes
output_spec["Nz"] = int64  # number of output altitudes


#: of start, stop and step where only some of them are given
OUTPUT_DEFAULTS = {"start": 0.0, "stop": 40e3, "step": 1e3}


@record(output_spec)
class OutputParameters:
    """The heights (m) at which concentrations are kept, besides the ground:
    start, start + step, ... and stop (set_altitudes).  None by default:
    start, stop and step are then NaN.  With any of them given the others
    default to 0, 40 km and 1 km."""
    def __init__(self, start=None, stop=None, step=None):
        self.set(start, stop, step)

    def set(self, start=None, stop=None, step=None):
        """Change start, stop or step; those not given (None) keep their
        values, or take the defaults if there were no heights."""
        new = {"start": start, "stop": stop, "step": step}
        new = {k: float(v) for k, v in new.items() if v is not None}
        old = OUTPUT_DEFAULTS
        if hasattr(self, "start") and not np.isnan(self.start):
            old = {"start": self.start, "stop": self.stop, "step": self.step}
        none = old is OUTPUT_DEFAULTS and all(np.isnan(v) for v in new.values())
        for k in old:
            setattr(self, k, np.float64(np.nan if none else new.get(k, old[k])))
        self.set_altitudes()

    def validate(self):
        if np.isnan(self.start):
            return 1             # no heights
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
        start = stop is that one height, and start = NaN no heights (as the
        Fortran set_altitudes)."""
        if np.isnan(self.start):
            self.altitudes = np.zeros(0, dtype=np.float64)
        elif self.stop == self.start:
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
        print("  Altitudes (m): " if self.Nz > 0 else "  Altitudes: none")
        for z in self.altitudes:
            print("    ", z)
        print("********************")


# pylint: disable=E1101
OutputParameters_type = OutputParameters._numba_type_

def _output_dict(p):
        if p.Nz == 0:
            return {}
        return {
            "start": float(p.start),
            "stop": float(p.stop),
            "step": float(p.step),
        }
