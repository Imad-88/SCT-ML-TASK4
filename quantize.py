import torch
import torch.nn as nn
from torch.quantization import quantize_dynamic

# Define the CNN model (same as in train.py and detect.py)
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

# Load the original model
model = GestureCNN()
model.load_state_dict(torch.load('gesture_model.pth'))
model.eval()

# Apply dynamic quantization to linear layers
quantized_model = quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)

# Save the quantized state_dict
torch.save(quantized_model.state_dict(), 'gesture_model_quantized.pth')

# Save the full quantized model as pickle
torch.save(quantized_model, 'gesture_model_quantized.pkl')

print("Quantized models saved as gesture_model_quantized.pth and gesture_model_quantized.pkl")
