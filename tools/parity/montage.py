"""Put several images side by side (top aligned) into one JPEG: montage.py out.jpg a.png b.png ..."""
import sys

import cv2
import numpy as np

ims = [cv2.imread(p) for p in sys.argv[2:]]
ims = [i for i in ims if i is not None]
h = max(i.shape[0] for i in ims)
row = [cv2.copyMakeBorder(i, 0, h - i.shape[0], 0, 8, cv2.BORDER_CONSTANT, value=(0, 0, 160)) for i in ims]
img = np.hstack(row)
s = min(1.0, 1900 / img.shape[1], 1400 / img.shape[0])
cv2.imwrite(sys.argv[1], cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
