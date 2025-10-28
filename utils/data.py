import os, glob

def list_images(folder):
    paths = []
    for ext in ('*.png','*.jpg','*.jpeg','*.bmp'):
        paths += glob.glob(os.path.join(folder, ext))
    return sorted(paths)
