import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class DRDataset(Dataset):
    def __init__(self, img_dir, label_csv, transform=None):
        self.img_dir = img_dir
        self.labels = pd.read_csv(label_csv)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img_name = self.labels.iloc[idx, 0].strip()
        label = int(self.labels.iloc[idx, 1]) 

        # Append file extension if missing
        if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_name += '.jpg'  # or '.png' depending on your files

        img_path = os.path.join(self.img_dir, img_name)


        # Add the debug print here:
        print("Loading image:", img_path)

        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# Define transforms for preprocessing images (resize, normalize)
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

# Example usage:
# train_dataset = DRDataset('train/', 'train_labels.csv', transform=transform)
# test_dataset = DRDataset('test/', 'test_labels.csv', transform=transform)
