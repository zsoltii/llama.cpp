import numpy as np, time, sys
from multiprocessing import Pool, Barrier
def work(n):
    a = np.ones(256*1024*1024//8)
    a.sum()
    t = time.time()
    for _ in range(4): a.sum()
    return 4*a.nbytes, time.time() - t
for p in (1, 2, 4, 8):
    with Pool(p) as pool:
        r = pool.map(work, range(p))
    print(p, "procs read GB/s", round(sum(x[0] for x in r) / max(x[1] for x in r) / 1e9, 1))
