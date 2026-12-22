from pathlib import Path
import argparse
import json
import cv2 as cv
from PIL import Image, ImageOps
import numpy as np
import torch
from chipunet import UNet, predict, root, device


# применяет выбранный на валидации вариант к новой фотографии
def segment(path, output):
    choice = json.loads((root/'after/selected.json').read_text())
    model = UNet().to(device)
    model.load_state_dict(torch.load(root/'after/unet.pt', map_location='cpu', weights_only=True)['state'])
    with Image.open(path) as im:
        a = np.array(ImageOps.exif_transpose(im).convert('RGB'))
    row = (path.stem, a, np.empty(a.shape[:2], dtype=bool), None, None)
    _, p = next(predict(model, [row], choice['width'], choice['flip']))
    m = p * 100 >= choice['th']
    output.mkdir(parents=True, exist_ok=False)
    Image.fromarray(m.astype('uint8')*255).save(output/'mask.png')
    a[m] = np.rint(a[m]*0.32 + np.array([31,224,184])*0.68).astype('uint8')
    Image.fromarray(a).save(output/'overlay.png')
    print('Выделено пикселей', int(m.sum()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    segment(args.image, args.out)
