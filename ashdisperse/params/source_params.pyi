import numpy as np

class SourceParameters:

    latitude: float
    longitude: float
    utmcode: int
    radius: float
    PlumeHeight: float
    MER: float
    duration: float
    name: str

    def __init__(self,
                 latitude: float = ... ,
                 longitude: float = ... ,
                 utmcode: int = ... ,
                 radius: float = 10e3,
                 PlumeHeight: float = 10e3,
                 MER: float = 1e6,
                 duration: float = 18000.0,
                 name: str = ""): ...
        
        
        
        
        
        
        
        
