import cv2, numpy as np
from PIL import Image

def read_rgb(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

def resize_long(img_rgb, long_side=512):
    h,w = img_rgb.shape[:2]
    if max(h,w) <= long_side: return img_rgb
    if h >= w:
        nh = long_side; nw = int(w*long_side/h)
    else:
        nw = long_side; nh = int(h*long_side/w)
    return cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
