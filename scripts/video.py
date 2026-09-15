"""Videos: `python scripts/video.py CLIP_DIR FIT_DIR [--scale 1.2 --coherent-only --stills 15,21]`
or `python scripts/video.py CLIP_DIR --cfi OUT.mp4` for the raw overlay."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cardiacrows import Clip                       # noqa: E402
from cardiacrows.video import vector_video, cfi_video   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip"); ap.add_argument("fit", nargs="?")
    ap.add_argument("--cfi", default=None); ap.add_argument("--out", default=None)
    ap.add_argument("--scale", type=float, default=1.2); ap.add_argument("--coherent-only", action="store_true")
    ap.add_argument("--stills", default=""); ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    clip = Clip.load(a.clip)
    stills = tuple(int(v) for v in a.stills.split(",") if v)
    if a.cfi:
        print("wrote", cfi_video(clip, a.cfi, stills=stills))
    else:
        print("wrote", vector_video(clip, a.fit, out=a.out, scale=a.scale, full=not a.coherent_only,
                                    stills=stills, gpu=a.gpu))


if __name__ == "__main__":
    main()
