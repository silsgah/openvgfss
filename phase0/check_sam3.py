"""Phase 0a: verify SAM3 imports under torch 2.1.2 via our shim, and that
build_sam3_image_model is reachable. We intentionally do NOT load weights yet
(weights may need to be fetched). Goal: prove the package is usable in-env.
"""
import sys
import time
import traceback
from pathlib import Path

# Ensure the openvgfss package root is on sys.path so the shim can import
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

print("[phase0] importing torch...")
import torch  # noqa: E402

print(f"[phase0] torch={torch.__version__}, cuda={torch.cuda.is_available()}, "
      f"device_count={torch.cuda.device_count()}")

print("[phase0] installing sam3 shim...")
import openvgfss._torch_compat  # noqa: E402,F401

print("[phase0] importing sam3...")
t0 = time.time()
try:
    import sam3
    from sam3 import build_sam3_image_model, build_sam3_predictor
except Exception:
    traceback.print_exc()
    print("[phase0] FAIL: sam3 import errored")
    sys.exit(1)
print(f"[phase0] sam3 import OK ({time.time()-t0:.2f}s); "
      f"path={sam3.__file__}")

print("[phase0] inspecting sam3 builder signatures...")
import inspect  # noqa: E402
print("  build_sam3_image_model:", inspect.signature(build_sam3_image_model))
print("  build_sam3_predictor  :", inspect.signature(build_sam3_predictor))

# What configs ship with the package?
sam3_dir = Path(sam3.__file__).parent
for sub in ["configs", "config", "weights"]:
    p = sam3_dir / sub
    if p.exists():
        print(f"  found {p}: {[x.name for x in p.iterdir()][:20]}")

print("[phase0] SUCCESS: sam3 importable under torch 2.1.2 with shim")
