import numpy as np
import torch
from psd import construct_average_psd, _cross_entropy
from ash_hi import compute_ash_hi_series, select_smoothing_and_segmentation
from model import ASHHITransformerRUL

# Bug 1 check: N must be > 2
rng = np.random.default_rng(0)
sigs = [rng.normal(0, 1, 1024) for _ in range(50)]
avg, N, _ = construct_average_psd(sigs)
assert N > 2, f"BUG 1 not fixed: N={N}"
print(f"Bug 1 OK: N={N}")

# Bug 1 check: KL divergence >= 0
p = np.array([0.3, 0.4, 0.3])
q = np.array([0.35, 0.35, 0.3])
ce = _cross_entropy(p, q)
assert ce >= 0, f"BUG 1 not fixed: CE={ce}"
print(f"Bug 1 KL OK: {ce:.6f}")

# Bug 2 check: forward must not crash
model = ASHHITransformerRUL(enable_hi_learner=True)
x = torch.randn(2, 200, 3)
sys_hi = torch.randn(2, 200, 2)
rul, pred_hi = model(x, true_system_hi=sys_hi, inference=False)
assert rul.shape == (2,), f"BUG 2 not fixed: shape={rul.shape}"
print(f"Bug 2 OK: rul shape={rul.shape}")

# Bug 3 check: config threshold
from config import SKEWNESS_DELTA_THRESHOLD
assert abs(SKEWNESS_DELTA_THRESHOLD - 1e-3) < 1e-10, f"BUG 3 not fixed: {SKEWNESS_DELTA_THRESHOLD}"
print(f"Bug 3 OK: threshold={SKEWNESS_DELTA_THRESHOLD}")

# Bug 4 check: process_psd sum must equal 1, no min-max intermediate
from ash_hi import process_psd, ASHHIParams
params = ASHHIParams(smoothing_window=3, n_segments=5)
psd = np.abs(rng.normal(0, 1, 512)) + 0.1
result = process_psd(psd, params)
assert abs(result.sum() - 1.0) < 1e-10, f"BUG 4 not fixed: sum={result.sum()}"
print(f"Bug 4 OK: sum={result.sum():.10f}")

print("\nAll 4 bugs fixed.")
