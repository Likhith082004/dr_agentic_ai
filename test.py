from torch.utils.data import DataLoader
from model import DRModel
from data_loader import DRDataset, transform
import torch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

test_dataset = DRDataset('test/', 'test_labels.csv', transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

model = DRModel(num_classes=5).to(device)
model.load_state_dict(torch.load('models/dr_resnet50.pth', map_location=device))
model.eval()

correct, total = 0, 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f'Test Accuracy: {100 * correct / total:.2f}%')
