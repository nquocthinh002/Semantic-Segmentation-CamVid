from model import SemanticSegmentationModel
from dataset import SemanticSegmentationDataset
from camvid_classses import CLASS_NAMES, IGNORE_INDEX
from metrics import pixel_accuracy, mean_iou, dice_score

from torch.utils.data import DataLoader

import torch

from tqdm.autonotebook import tqdm

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_set = SemanticSegmentationDataset(root='D:/AI/datasets/CamVid', split='train', image_size=(320, 240))
    val_set = SemanticSegmentationDataset(root='D:/AI/datasets/CamVid', split='val', image_size=(320, 240))

    train_loader = DataLoader(dataset=train_set, batch_size=8, shuffle=True, drop_last=True)
    val_loader = DataLoader(dataset=val_set, batch_size=8, shuffle=False, drop_last=False)

    #initialize the model
    model = SemanticSegmentationModel(in_channels=3, out_channels=len(CLASS_NAMES))

    #Define the loss function and optimizer
    criterion = criterion = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

    #Training loop
    best_val_loss = float('inf')
    best_val_miou = 0.0
    num_epochs = 300
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        train_loop = tqdm(train_loader, colour='magenta')
        for images, masks in train_loop:
            images = images.to(device)
            masks = masks.to(device)

            #Forward pass
            outputs = model(images)
            loss = criterion(outputs, masks)
            train_loss += loss.item()

            #Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loop.set_description(f'Epoch [{epoch+1}/{num_epochs}], Loss:{loss.item():.4f}')
            train_loop.set_postfix(loss=loss.item())
        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        val_accuracy = 0.0
        val_miou = 0.0
        val_dice = 0.0
        val_loop = tqdm(val_loader, colour='green')
        with torch.no_grad():
            for images, masks in val_loop:
                images = images.to(device)
                masks = masks.to(device)

                outputs = model(images)
                val_loss += criterion(outputs, masks).item()

                val_accuracy += pixel_accuracy(outputs, masks)
                val_miou += mean_iou(outputs, masks, num_classes=len(CLASS_NAMES))
                val_dice += dice_score(outputs, masks, num_classes=len(CLASS_NAMES))

        val_loss /= len(val_loader)
        val_accuracy /= len(val_loader)
        val_miou /= len(val_loader)
        val_dice /= len(val_loader)

        print(f'train_loss:     {train_loss:.4f}')
        print(f'val_loss:       {val_loss:.4f}')
        print(f'pixel_accuracy: {(val_accuracy*100):.2f}%')
        print(f'mean_iou:       {val_miou:.4f}')
        print(f'dice_score:     {val_dice:.4f}')

        if val_loss < best_val_loss:
            best_val_loss = val_loss

        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_miou': best_val_miou,
            'best_val_loss': best_val_loss   
        }

        if val_miou > best_val_miou:
            best_val_miou = val_miou
            checkpoint['best_val_loss'] = best_val_loss
            torch.save(checkpoint, './checkpoints/best_model.pt')
            print(f'saved model with best_val_miou:{best_val_miou:.4f}')
        torch.save(checkpoint, './checkpoints/last_model.pt')


if __name__ == '__main__':
    train()