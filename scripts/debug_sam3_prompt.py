
"""For each cat-containing val image in the first 50 episodes, print:
    - SAM3 cat top score
    - max competing-class score on the cat region
    - pipeline final cat-pred pixel count vs cat-GT pixel count
This pins down whether cat=0% is recall (SAM3 doesn't fire) or
arbitration (cat fires but another class out-scores it)."""
import sys, numpy as np
from pathlib import Path
OPENVGFSS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OPENVGFSS_DIR))
sys.path.insert(0, str(OPENVGFSS_DIR.parent / "dinov2-m2former-npgfss"))
import openvgfss._torch_compat  # noqa: F401
import cv2, torch
from src.dataset.classes import classId2className
from src.dataset.dataset import get_val_loader
from src.util import get_cfg, setup_seed
from openvgfss.clip_scoring import CLIPScorer
from openvgfss.pipeline import OpenVGFSSPipeline
from openvgfss.sam_backend import SAMBackend
from openvgfss.support_utils import _denormalize_to_uint8

import argparse
parser = argparse.ArgumentParser()
args = get_cfg(parser)
setup_seed(args.manual_seed)
args.train_list = str(OPENVGFSS_DIR.parent / "dinov2-m2former-npgfss" / args.train_list)
args.val_list   = str(OPENVGFSS_DIR.parent / "dinov2-m2former-npgfss" / args.val_list)
args.data_root  = str(OPENVGFSS_DIR / args.data_root) if not Path(args.data_root).is_absolute() else args.data_root

val_loader, val_data = get_val_loader(args)
PASCAL = dict(classId2className["pascal"])
base_names  = [PASCAL[i] for i in val_data.base_class_list]
novel_names = [PASCAL[i] for i in val_data.novel_class_list]
all_names   = base_names + novel_names

sam = SAMBackend(sam_version="sam3"); clip = CLIPScorer()
p = OpenVGFSSPipeline(
    sam=sam, clip=clip,
    cache_root=OPENVGFSS_DIR / "cache" / "llava_grounding",
    base_classes=base_names, novel_classes=novel_names,
    split="pascal_val_split0_full",
    tier1_mode="sam3_pcs", sam3_score_floor=0.20,
    sam3_use_llava_gate=False, sam3_support_alpha=0.0,
    tier2_enabled=True,
)

cat_idx_pred = (all_names.index("cat") + 1) if "cat" in all_names else None
cat_idx_gt   = 3   # cat in remapped scheme on split 0 (base=1..15 in PASCAL id order)

print(f"\nIterating first 50 episodes; flagging cat-containing GT...")
it = iter(val_loader)
for ep in range(50):
    qry_img, q_label, _, img_path = next(it)
    gt = q_label.squeeze().cpu().numpy()
    cat_gt_pixels = int((gt == cat_idx_gt).sum())
    if cat_gt_pixels < 50:
        continue
    img_rgb = _denormalize_to_uint8(qry_img, args.mean, args.std)[0]
    image_id = Path(img_path[0] if isinstance(img_path,(list,tuple)) else img_path).stem
    pred = p.predict(img_rgb, image_id)
    cat_pred_pixels = int((pred.label_map == cat_idx_pred).sum()) if cat_idx_pred else 0
    cat_pred_pixels = int((pred.label_map == cat_idx_pred).sum()) if cat_idx_pred else 0
    cat_score = pred.debug["per_class_scores"].get("cat", 0.0)
    inter = int(((pred.label_map == cat_idx_pred) & (gt == cat_idx_gt)).sum())
    competitors = sorted(
        [(c, s) for c, s in pred.debug["per_class_scores"].items() if c != "cat"],
        [(c, s) for c, s in pred.debug["per_class_scores"].items() if c != "cat"],
        key=lambda kv: -kv[1],
    )[:3]
    print(f"  ep{ep:>3d} {image_id}: cat_gt={cat_gt_pixels:>6d}  "
        f"cat_pred={cat_pred_pixels:>6d}  cat_score={cat_score:.3f}  "
        f"intersect={inter:>6d}  top_competitors={competitors}")
    )[:3]
    print(f"  ep{ep:>3d} {image_id}: cat_gt={cat_gt_pixels:>6d}  "
        f"cat_pred={cat_pred_pixels:>6d}  cat_score={cat_score:.3f}  "
        f"intersect={inter:>6d}  top_competitors={competitors}")