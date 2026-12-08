"""Compare the fused randomized SVD against the original chunked path; time both."""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adamixture.model.svd_gpu import SVD_gpu  # noqa: E402
from adamixture.src import utils  # noqa: E402
from adamixture.src.compat import Device  # noqa: E402

utils.load_extensions(Device("gpu"))
d = np.load(sys.argv[1])
K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
M = int(d["M"])
dev = torch.device("cuda")
G = torch.from_numpy(np.ascontiguousarray(d["Gp"])).to(dev)
N = G.shape[1]
tpb = utils.get_tuning_params(dev)
f = utils.calculate_frequencies_gpu(G, M, 8192, Device("gpu"), tpb)


def run(fused):
    utils._FUSED_AVAILABLE = fused
    SVD_gpu(G, N, M, f, K, 42, 5, 1e-1, 8192, dev, tpb)
    torch.cuda.synchronize()
    t = time.time()
    out = SVD_gpu(G, N, M, f, K, 42, 5, 1e-1, 8192, dev, tpb)
    torch.cuda.synchronize()
    return out, time.time() - t


(Uf, Sf, Vf), tf = run(True)
(Uo, So, Vo), to = run(False)
utils._FUSED_AVAILABLE = True
print(f"S fused   {Sf.cpu().numpy().round(2)}")
print(f"S orig    {So.cpu().numpy().round(2)}")
print(f"max rel S diff {((Sf - So).abs() / So).max().item():.2e}")
cu = torch.linalg.svdvals(Uf.T.double() @ Uo.double()).min().item()
cv = torch.linalg.svdvals(Vf.T.double() @ Vo.double()).min().item()
print(f"subspace cos (min) U {cu:.6f} V {cv:.6f}")
print(f"time fused {tf * 1e3:.1f} ms  orig {to * 1e3:.1f} ms")
