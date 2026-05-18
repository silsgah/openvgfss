
# Alignment-principle probe (PASCAL split-0)

max_episodes=200  n_runs=1  date=2026-05-16T16:11:10+00:00

| Tier-1 backbone | preprocessing | base | novel | HM |
|:---|:---|----------:|-----------:|---------:|
| SAM3-PCS | letterbox (fix) | 75.94% | 70.14% | 72.92% |
| SAM3-PCS | square_stretch (buggy) | 40.93% | 31.81% | 35.79% |
| SAM2 + CLIP rerank | letterbox (fix) | 26.19% | 31.51% | 28.61% |
| SAM2 + CLIP rerank | square_stretch (buggy) | 15.35% | 10.19% | 12.25% |

Reading. A drop of >10 HM from letterbox to square_stretch in BOTH
backbones is the alignment-principle evidence. A drop only on SAM3
and not on SAM2 means the failure mode is SAM3-specific. A drop in
neither means the principle does not transfer.
