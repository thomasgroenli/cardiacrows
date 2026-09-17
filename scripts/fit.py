"""Fit a clip with the recipe.

    PYTHONPATH=~/projects/volkano python scripts/fit.py CLIP_DIR OUT_DIR [--gpu 1] [--cont .3 --mom .3 ...]

Any Recipe field is a --flag (tuples comma-separated). Writes the summary
(recipe.json, scores.json, trace.json) to OUT_DIR; --save full adds coef.npz
and system.npz for the diagnostic and video scripts.
"""
import argparse
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cardiacrows import Clip, Recipe, fit   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip"); ap.add_argument("out"); ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--save", choices=("summary", "full"), default="summary",
                    help="full also writes coef.npz/system.npz (needed by scripts/diag.py and video.py)")
    for f in dataclasses.fields(Recipe):
        if f.type == "tuple" or isinstance(f.default, tuple):
            ap.add_argument(f"--{f.name}", type=lambda v: tuple(int(t) for t in v.split(",")), default=f.default)
        elif isinstance(f.default, bool):
            ap.add_argument(f"--{f.name}", type=lambda v: v.lower() in ("1", "true", "yes"), default=f.default)
        else:
            ap.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    a = ap.parse_args()
    recipe = Recipe(**{f.name: getattr(a, f.name) for f in dataclasses.fields(Recipe)})
    clip = Clip.load(a.clip)
    res = fit(clip, recipe, out=a.out, gpu=a.gpu, save=a.save)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["scores"].items()})


if __name__ == "__main__":
    main()
