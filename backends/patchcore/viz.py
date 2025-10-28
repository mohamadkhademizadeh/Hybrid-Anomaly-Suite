import numpy as np, cv2, matplotlib.pyplot as plt

def heatmap_from_scores(hw, scores, sigma=4):
    H, W = hw
    heat = np.array(scores, dtype=np.float32).reshape(H, W)
    heat = cv2.GaussianBlur(heat, (0,0), sigmaX=sigma, sigmaY=sigma)
    heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
    return heat

def overlay_heatmap(image_rgb, heatmap, alpha=0.5):
    cm = (plt.cm.jet(heatmap)[:,:,:3]*255).astype('uint8')
    cm = cv2.resize(cm, (image_rgb.shape[1], image_rgb.shape[0]))
    out = cv2.addWeighted(image_rgb, 1-alpha, cm, alpha, 0)
    return out
