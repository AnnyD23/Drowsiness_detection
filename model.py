import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import os

# 1. Define Data Transformations and Loaders
# This section remains the same.
data_transforms = {
    'train': transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((24, 24)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ]),
    'valid': transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((24, 24)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ]),
}

data_dir = 'data'
if not os.path.isdir(data_dir):
    print(f"Error: Data directory '{data_dir}' not found.")
    print("Please ensure your 'data' folder with 'train/Open', 'train/Closed', etc. exists.")
    exit()

image_datasets = {x: ImageFolder(os.path.join(data_dir, x), data_transforms[x])
                  for x in ['train', 'valid']}
dataloaders = {x: DataLoader(image_datasets[x], batch_size=32, shuffle=True, num_workers=0)
               for x in ['train', 'valid']}
dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'valid']}
class_names = image_datasets['train'].classes
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print(f"Training on device: {device}")
print(f"Classes: {class_names}")

# 2. Define the Corrected CNN Architecture
class DrowsinessNet(nn.Module):
    def __init__(self):
        super(DrowsinessNet, self).__init__()
        # Corrected convolutional layers with proper pooling
        self.conv_layers = nn.Sequential(
            # Input: 1x24x24
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2),  # Corrected: Downsample features. Output: 32x12x12

            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2),  # Corrected: Downsample features. Output: 64x6x6

            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2),  # Corrected: Downsample features. Output: 128x3x3
            
            nn.Dropout(0.25)
        )
        # Corrected fully connected layers with correct input size
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            # Corrected: Input size must match the output of conv_layers (128 * 3 * 3 = 1152)
            nn.Linear(128 * 3 * 3, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 2) # Output layer for 2 classes: Open/Closed
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

model = DrowsinessNet().to(device)
print(model)

# 3. Define Loss Function and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. Training Loop (remains the same)
def train_model(model, criterion, optimizer, num_epochs=15):
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)

        for phase in ['train', 'valid']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]
            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
    return model

if __name__ == '__main__':
    # Train the model
    trained_model = train_model(model, criterion, optimizer, num_epochs=15)

    # Save the trained model
    if not os.path.isdir('models'):
        os.makedirs('models')
    torch.save(trained_model.state_dict(), 'models/pytorch_cnn_drowsiness.pth')
    print("\nModel training complete and saved to models/pytorch_cnn_drowsiness.pth")