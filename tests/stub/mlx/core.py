import numpy as np
__version__="stub"
class A(np.ndarray):
    pass
class array(np.ndarray):
    def __new__(cls, x): return np.asarray(x, dtype=np.int64).view(cls)
def argmax(x, axis=-1): return np.argmax(x, axis=axis)
def eval(*a, **k): pass
class _R:
    def seed(self, s): pass
random=_R()
