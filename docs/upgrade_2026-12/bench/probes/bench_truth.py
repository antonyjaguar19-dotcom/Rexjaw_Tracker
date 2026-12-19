import sys
_a=sys.argv; sys.argv=["x"]
sys.path.insert(0,"bench")
from bench import plate_truth
sys.argv=_a

import cv2, numpy as np
_lut=np.array([(v/255/12.92 if v/255<=.04045 else ((v/255+.055)/1.055)**2.4) for v in range(256)],np.float32)
def load(s,f):
    b=_lut[cv2.imread(f"E:/QC_3DE_vs_RexJaw/shots/{s}/plates/{f:04d}.png")]
    return np.power(b@np.array([.0722,.7152,.2126],np.float32),1/2.2).astype(np.float32)
