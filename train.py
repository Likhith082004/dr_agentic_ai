import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from model import DRModel
from data_loader import DRDataset, transform

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load datasets
train_dataset = DRDataset('train/', 'train_labels.csv', transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# Initialize model, optimizer
model = DRModel(num_classes=5).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
num_epochs = 5

for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = F.cross_entropy(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f'Epoch {epoch+1}/{num_epochs}, Loss: {total_loss/len(train_loader)}')

# Save model weights
torch.save(model.state_dict(), 'models/dr_resnet50.pth')
