from model import SemanticSegmentationModel
from dataset import SemanticSegmentationDataset

from camvid_classses import CLASS_NAMES, IGNORE_INDEX

import os
import matplotlib.pyplot as plt
import numpy as np
import torch


if __name__ == '__main__':
    device = torch.device('cpu')
    test_set = SemanticSegmentationDataset(root='D:/AI/datasets/CamVid', split='test', image_size=(200, 150))

    checkpoint = torch.load('./checkpoints/best_model.pt', map_location=device)
    model = SemanticSegmentationModel(out_channels=len(CLASS_NAMES))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    os.makedirs('./outputs', exist_ok=True)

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

    tmp = 150
    for index in range(tmp, tmp+4):
        image, mask = test_set[index]

        # add batch dimension
        input_tensor = image.unsqueeze(0).to(device)

        #prediction
        with torch.no_grad():
            output = model(input_tensor)
            prediction = torch.argmax(output, dim=1)

        prediction = prediction.squeeze(0).cpu().numpy()
        image_display = image.permute(1, 2, 0).numpy()
        mask_numpy = mask.numpy()

        print(prediction)
        print(mask_numpy)

        colored_mask = np.zeros((mask_numpy.shape[0], mask_numpy.shape[1], 3), dtype=np.uint8)
        colored_prediction = np.zeros((prediction.shape[0], prediction.shape[1], 3), dtype=np.uint8)

        for class_id in range(len(CLASS_NAMES)):
            colored_mask[mask_numpy == class_id] = colors[class_id]
            colored_prediction[prediction == class_id] = colors[class_id]

        colored_mask[mask_numpy == IGNORE_INDEX] = [0, 0, 0]
        colored_prediction[prediction == IGNORE_INDEX] = [0, 0, 0]

        # create overlay
        overlay = image_display.copy()

        valid_pixes = mask_numpy != IGNORE_INDEX
        overlay[valid_pixes] = 0.5*image_display[valid_pixes] + 0.5*(colored_prediction[valid_pixes] / 255.0)

        #display
        plt.figure(figsize=(4, 12))

        plt.subplot(4, 1, 1)
        plt.imshow(image_display)
        plt.axis("off")

        plt.subplot(4, 1, 2)
        plt.imshow(colored_prediction)
        plt.axis("off")

        plt.subplot(4, 1, 3)
        plt.imshow(overlay)
        plt.axis("off")

        plt.subplot(4, 1, 4)
        plt.imshow(colored_mask)
        plt.axis("off")

        plt.show()