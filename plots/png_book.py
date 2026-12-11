#!/usr/bin/env python3
"""Several PNGs as one PDF, one page each in the order given (so they open as one document), e.g.

    python3 plots/png_book.py OUT.pdf work/coarse_rect_gl549/meshes/*_all.png
"""
import sys

from PIL import Image

out, pngs = sys.argv[1], sys.argv[2:]
ims = [Image.open(p).convert("RGB") for p in pngs]
ims[0].save(out, save_all=True, append_images=ims[1:], resolution=150)
print(f"wrote {out}: {len(ims)} pages")
