import torch
import torch.nn as nn
from torchvision import transforms
import PIL.Image as Image
import numpy as np

# Define the CNN model (same as in train.py)
class GestureCNN(nn.Module):
    def __init__(self, num_classes=8):
        super(GestureCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.fc1 = nn.Linear(128 * 16 * 16, 512)
        self.fc2 = nn.Linear(512, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.view(-1, 128 * 16 * 16)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# Load the quantized trained model
model = torch.load('gesture_model_quantized.pkl', weights_only=False)
model.eval()

# Gesture classes
classes = ['closedFist', 'fingerCircle', 'fingerSymbols', 'multiFingerBend', 'openPalm', 'semiOpenFist', 'semiOpenPalm', 'singleFingerBend']

# Transform for input
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Create a dummy image (random noise as placeholder for a hand image)
dummy_img = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
pil_img = Image.fromarray(dummy_img)
input_tensor = transform(pil_img).unsqueeze(0)

# Run inference
with torch.no_grad():
    output = model(input_tensor)
    pred = torch.argmax(output, dim=1).item()

print(f"Predicted gesture: {classes[pred]}")
print("Model loaded and inference successful.")
