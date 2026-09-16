"""Branch panel + residual split for a fit:
    python scripts/diag.py CLIP_DIR FIT_DIR [--frames 20,21,22,23]"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cardiacrows import Clip, Recipe                                   # noqa: E402
from cardiacrows.diagnostics import branch_panel, branch_stats, residual_split   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip"); ap.add_argument("fit"); ap.add_argument("--frames", default="20,21,22,23")
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    clip = Clip.load(a.clip); frames = [int(v) for v in a.frames.split(",")]
    rp = os.path.join(a.fit, "recipe.json")
    R = Recipe(**json.load(open(rp))) if os.path.exists(rp) else Recipe()
    for f, st in branch_stats(clip, a.fit, frames, R.coh_min, period=R.period).items():
        print(f"f{f}: n {st['n']:,}; raw |s|>.8vN {100*st['raw_near']:.1f}%; model k=-1 {100*st['k_neg']:.1f}% "
              f"k=+1 {100*st['k_pos']:.1f}%; wrapped resid {st['resid']:.3f}; max |v_r| {st['max_vr']:.2f}")
    print("wrote", branch_panel(clip, a.fit, frames, coh_min=R.coh_min, period=R.period))
    x, s, fi, mask = clip.samples(R.coh_min, period=R.period)
    w, _ = clip.phase_weights(mask, R.n_pack, mixture=(R.weights >= 2), verbose=False) if R.weights else (None, None)
    if w is not None:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in residual_split(clip, a.fit, w, R.coh_min, period=R.period).items()})


if __name__ == "__main__":
    main()
