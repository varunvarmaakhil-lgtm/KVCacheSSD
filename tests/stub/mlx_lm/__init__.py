__version__="stub"
import time, numpy as np
class Model:
    def __call__(self, x, cache):
        n = x.shape[-1]
        cache[0].n += n
        time.sleep(0.00002*n + 0.0005)   # fake cost
        return np.random.rand(1, n, 50)
def load(name): return Model(), None
