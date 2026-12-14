from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image

import torch
import numpy as np
import matplotlib.pyplot as plt
#-------------
from camvid_classses import CLASS_NAMES, CLASS_COLORS, IGNORE_COLOR, IGNORE_INDEX

class SemanticSegmentationDataset(Dataset):
    def __init__(self, root, split='train', image_size=(100, 75)):
        self.image_size = image_size
        self.image_dir = Path(root) / split
        self.mask_dir = Path(root) / f'{split}_labels'

        self.image_paths = sorted(self.image_dir.glob('*.png'))
        self.mask_paths = sorted(self.mask_dir.glob('*_L.png'))


        if len(self.image_paths) != len(self.mask_paths):
            raise RuntimeError(
                f'images:{len(self.image_paths)} -:- masks:{len(self.mask_paths)}'
            )



    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        mask_path = self.mask_paths[index]

        #Load image and mask
        image = Image.open(image_path).convert('RGB')
        mask = Image.open(mask_path).convert('RGB')

        #Resize
        image = image.resize(self.image_size, Image.Resampling.BILINEAR)
        mask = mask.resize(self.image_size, Image.Resampling.NEAREST)

        #Convert to Numpy
        image = np.asarray(image, dtype=np.float32) / 255.0
        mask = np.asarray(mask, dtype=np.uint8)

        #RGB mask -> class ID
        label = np.full(mask.shape[:2], IGNORE_INDEX, dtype=np.uint8)
        for color, class_id in CLASS_COLORS.items():
            matches = np.all(mask == color, axis=-1)
            label[matches] = class_id
        #ignore void pixels
        void_matches = np.all(mask == IGNORE_COLOR, axis=-1)
        label[void_matches] = IGNORE_INDEX

        #CHW format
        image = torch.from_numpy(image.transpose(2, 0, 1).copy()).float()
        label = torch.from_numpy(label.astype(np.int64))

        return image, label




if __name__ == '__main__':

    dataset = SemanticSegmentationDataset(root='D:/AI/datasets/CamVid', split='val', image_size=(200, 150))
    # print(dataset.image_dir)
    # print(dataset.mask_dir)
    # print(len(dataset))

    image, mask = dataset[20]
    # print(image.shape, mask.shape)


    image_display = image.permute(1, 2, 0).numpy()
    
    # A simple visualization color for each class
    colors = np.array([
        [128, 128, 128],  # Sky
        [128, 0, 0],      # Building
        [192, 192, 128],  # Pole
        [128, 64, 128],   # Road
        [0, 0, 192],      # Pavement
        [128, 128, 0],    # Tree
        [192, 128, 128],  # SignSymbol
        [64, 64, 128],    # Fence
        [64, 0, 128],     # Car
        [64, 64, 0],      # Pedestrian
        [0, 128, 192],    # Bicyclist
    ], dtype=np.uint8)

    mask_numpy = mask.numpy()

    colored_mask = np.zeros((mask_numpy.shape[0], mask_numpy.shape[1], 3), dtype=np.uint8)

    for class_id in range(len(CLASS_NAMES)):
        colored_mask[mask_numpy == class_id] = colors[class_id]

    colored_mask[mask_numpy == IGNORE_INDEX] = [0, 0, 0]

    # create overlay
    overlay = image_display.copy()

    valid_pixes = mask_numpy != IGNORE_INDEX
    overlay[valid_pixes] = 0.5*image_display[valid_pixes] + 0.5*(colored_mask[valid_pixes] / 255.0)

    #display
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(image_display)
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(colored_mask)
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(overlay)
    plt.axis("off")

    plt.show()


