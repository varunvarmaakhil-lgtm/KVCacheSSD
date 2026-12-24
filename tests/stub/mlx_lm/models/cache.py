import json, numpy as np
class C:
    def __init__(self, n=0): self.n=n
    @property
    def state(self): return (np.zeros(self.n), np.zeros(self.n), np.zeros(1))
    @state.setter
    def state(self, kv): self.n = len(kv[0])
    @property
    def meta_state(self): return str(self.n)
    @meta_state.setter
    def meta_state(self, v): pass
def make_prompt_cache(model): return [C()]
def save_prompt_cache(path, cache, metadata=None):
    with open(path,"w") as f: f.write(json.dumps(cache[0].n))
def load_prompt_cache(path):
    with open(path) as f: return [C(int(f.read()))]
def trim_prompt_cache(cache, n):
    for c in cache: c.n -= n
    return n
