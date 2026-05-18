import sys, numpy as np
from pathlib import Path
OPENVGFSS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OPENVGFSS_DIR))
sys.path.insert(0, str(OPENVGFSS_DIR.parent / "dinov2-m2former-npgfss"))
import openvgfss._torch_compat  # noqa: F401
import cv2
from src.dataset.classes import classId2className
from openvgfss.clip_scoring import CLIPScorer
from openvgfss.pipeline import OpenVGFSSPipeline
from openvgfss.sam_backend import SAMBackend

QUERY = sys.argv[1]
img = cv2.cvtColor(cv2.imread(QUERY), cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (1024, 1024))

PASCAL = dict(classId2className["pascal"])
print("PASCAL_NAME_FOR_IDX[8] =", repr(PASCAL[8]))

base_ids = [6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]   # split-0 base
novel_ids = [1,2,3,4,5]                                  # split-0 novel
base_names = [PASCAL[i] for i in base_ids]
novel_names = [PASCAL[i] for i in novel_ids]

sam = SAMBackend(sam_version="sam3")
clip = CLIPScorer()
p = OpenVGFSSPipeline(
    sam=sam, clip=clip,
    cache_root=OPENVGFSS_DIR / "cache" / "llava_grounding",
    base_classes=base_names, novel_classes=novel_names,
    split="pascal_val_split0_full",
    tier1_mode="sam3_pcs",
    sam3_score_floor=0.20, sam3_use_llava_gate=False, sam3_support_alpha=0.0,
    tier2_enabled=True,
)

# Test all 20 classes for SAM3 PCS recall, with floor=0.05.
sam.set_image(img)
print("\n--- SAM3 PCS scores (floor=0.05) ---")
for cls in base_names + novel_names:
    cands = sam.predict_text_concept(cls, confidence_threshold=0.05)
    if cands:
        scores = sorted([c.score for c in cands], reverse=True)[:3]
        print(f"  {cls:<14s} n={len(cands):2d}  top3={[round(s,3) for s in scores]}")
sam.reset()

# Run full pipeline.
pred = p.predict(img, image_id=Path(QUERY).stem)
print("\n--- After tier-2 refinement, per-class pixel counts ---")
for cls, m in pred.per_class_masks.items():
    score = pred.debug["per_class_scores"].get(cls, 0.0)
    print(f"  {cls:<14s} pixels={int(m.sum()):>7d}  score={score:.3f}")

print("\n--- label_map unique values + counts ---")
vals, counts = np.unique(pred.label_map, return_counts=True)
all_classes = base_names + novel_names
for v, c in zip(vals, counts):
    name = "bg" if v == 0 else all_classes[v - 1]
    print(f"  cls_idx={v:>2d} ({name:<14s}) {c:>7d} pixels")