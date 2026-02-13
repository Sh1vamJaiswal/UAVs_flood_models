

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import numpy as np

# === Define SaliencyNet Architecture ===
class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=False):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout2d(0.5))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

class UpConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        self.conv = ConvBNReLU(out_channels * 2, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat((x, skip), dim=1)
        return self.conv(x)

class SaliencyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = ConvBNReLU(3, 64)
        self.enc2 = ConvBNReLU(64, 128)
        self.enc3 = ConvBNReLU(128, 256)
        self.enc4 = ConvBNReLU(256, 512)
        self.pool = nn.MaxPool2d(2, 2)

        self.up3 = UpConv(512, 256)
        self.up2 = UpConv(256, 128)
        self.up1 = UpConv(128, 64)

        self.pred = nn.Conv2d(64, 1, kernel_size=1)
        self.refine1 = ConvBNReLU(1, 64)
        self.refine2 = ConvBNReLU(64, 64)
        self.refine_out = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        d3 = self.up3(e4, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)

        coarse = torch.sigmoid(self.pred(d1))
        r = self.refine1(coarse)
        r = self.refine2(r)
        residual = torch.sigmoid(self.refine_out(r))
        refined = torch.sigmoid(coarse + residual)
        return refined

# === File Paths ===
image_path = "./data/hit-uav/images/train/1_60_90_0_04296.jpg"
label_txt_path = "./data/hit-uav/labels/train/1_60_90_0_04296.txt"
image = Image.open(image_path).convert("RGB")
width, height = image.size

# === Load YOLO TXT Labels and Create Ground Truth Mask ===
mask = Image.new("L", (width, height), 0)
draw = ImageDraw.Draw(mask)

with open(label_txt_path, "r") as f:
    lines = f.readlines()

for line in lines:
    parts = line.strip().split()
    if len(parts) != 5:
        continue
    class_id, x_center, y_center, box_w, box_h = map(float, parts)

    xc = x_center * width
    yc = y_center * height
    w = box_w * width
    h = box_h * height

    x0 = int(xc - w / 2)
    y0 = int(yc - h / 2)
    x1 = int(xc + w / 2)
    y1 = int(yc + h / 2)

    draw.rectangle([x0, y0, x1, y1], fill=255, outline=255)

# === Resize Image & Mask for Model Input ===
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])
input_tensor = transform(image).unsqueeze(0)  # [1, 3, 256, 256]
mask_tensor = transform(mask).unsqueeze(0)    # [1, 1, 256, 256]

# === Run Saliency Model ===
model = SaliencyNet()
model.eval()
with torch.no_grad():
    saliency_output = model(input_tensor)
    saliency_map = saliency_output.squeeze().cpu().numpy()
    saliency_map = (saliency_map * 255).astype(np.uint8)

# === Resize Ground Truth Mask for Display
resized_mask = mask.resize((256, 256))

# === Enhanced Fusion (70% Image + 30% Enhanced Saliency)
resized_image = image.resize((256, 256))
image_np = np.array(resized_image).astype(np.float32) / 255.0
saliency_map_norm = saliency_map.astype(np.float32) / 255.0
saliency_3ch = np.stack([saliency_map_norm] * 3, axis=-1)

mask_np = np.array(resized_mask).astype(np.float32) / 255.0
mask_3ch = np.stack([mask_np] * 3, axis=-1)

enhanced_saliency = saliency_3ch * 1.5
background_darken = image_np * 0.6 * (1 - mask_3ch)

fused = (0.6 * image_np + 0.4 * enhanced_saliency) * mask_3ch + background_darken
fused = np.clip(fused * 255, 0, 255).astype(np.uint8)
fused_image = Image.fromarray(fused)

# === Display Results
plt.figure(figsize=(15, 4))

plt.subplot(1, 3, 1)
plt.title("Original Thermal Image")
plt.imshow(resized_image)
plt.axis('off')

plt.subplot(1, 3, 2)
plt.title("Label-Based Saliency Mask")
plt.imshow(resized_mask, cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.title("Fused Image (Enhanced)")
plt.imshow(fused_image)
plt.axis('off')

plt.tight_layout()
plt.show()









import os
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torchvision import transforms, models
from tqdm import tqdm

# ======== GhostModule Definition ========
class GhostModule(nn.Module):
    def __init__(self, inp, oup, ratio=2):
        super(GhostModule, self).__init__()
        init_channels = int(oup / ratio)
        new_channels = oup - init_channels

        self.primary_conv = nn.Sequential(
            nn.Conv2d(inp, init_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.ReLU(inplace=True)
        )
        self.cheap_operation = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, 3, 1, 1, groups=init_channels, bias=False),
            nn.BatchNorm2d(new_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        return torch.cat([x1, x2], dim=1)

# ======== Hybrid Feature Extractor ========
class HybridFeatureExtractor(nn.Module):
    def __init__(self):
        super(HybridFeatureExtractor, self).__init__()
        base = models.shufflenet_v2_x1_0(pretrained=True)  # outputs 1024 channels
        self.backbone = nn.Sequential(*list(base.children())[:-1])  # remove classifier
        self.ghost = GhostModule(1024, 256)  # Match input to backbone output
        self.pool = nn.AdaptiveAvgPool2d((1, 1))  # output [B, 256, 1, 1]

    def forward(self, x):
        x = self.backbone(x)  # [B, 1024, 7, 7]
        x = self.ghost(x)     # [B, 256, 7, 7]
        x = self.pool(x)      # [B, 256, 1, 1]
        return x.view(x.size(0), -1)  # [B, 256]

# ======== Directories ========
input_dir = "./output/fused_train"
output_dir = "./Featured_output"
os.makedirs(output_dir, exist_ok=True)

# ======== Image Transform ========
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ======== Load Model ========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = HybridFeatureExtractor().to(device)
model.eval()

# ======== Process All Images ========
with torch.no_grad():
    for fname in tqdm(os.listdir(input_dir), desc="Extracting features"):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(input_dir, fname)
            img = Image.open(img_path).convert("RGB")
            tensor = transform(img).unsqueeze(0).to(device)

            features = model(tensor).squeeze().cpu().numpy()
            save_path = os.path.join(output_dir, os.path.splitext(fname)[0] + ".npy")
            np.save(save_path, features)

print(f"\n✅ Feature extraction complete. Files saved to: {output_dir}")









import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image

# ==================== CONFIG ====================
fused_image_dir = './output/fused_train'  # Update path as needed
label_dir = './data/hit-uav/labels/train'
num_classes = 5  # Update according to your dataset
batch_size = 2
input_size = 224
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# =================================================

# ==================== Dataset ====================
class YOLODataset(Dataset):
    def __init__(self, image_dir, label_dir, transform=None):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.transform = transform
        self.image_files = [f for f in os.listdir(image_dir) if f.endswith('.jpg')]

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        image_path = os.path.join(self.image_dir, img_name)
        label_path = os.path.join(self.label_dir, img_name.replace('.jpg', '.txt'))

        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        boxes = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    cls, x_center, y_center, width, height = map(float, line.strip().split())
                    boxes.append([cls, x_center, y_center, width, height])
        boxes = torch.tensor(boxes) if boxes else torch.zeros((0, 5))

        return image, boxes

# ==================== Collate Function ====================
def collate_fn(batch):
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    images = torch.stack(images, dim=0)
    return images, targets

# ==================== Model ====================
class ShuffleNetHead(nn.Module):
    def __init__(self, num_classes):
        super(ShuffleNetHead, self).__init__()
        base_model = models.shufflenet_v2_x1_0(pretrained=True)

        self.backbone = nn.Sequential(
            base_model.conv1,
            base_model.maxpool,
            base_model.stage2,
            base_model.stage3,
            base_model.stage4,
            base_model.conv5,
            nn.AdaptiveAvgPool2d((1, 1))  # Output: [batch_size, 1024, 1, 1]
        )

        self.head = nn.Sequential(
            nn.Flatten(),                   # [batch_size, 1024]
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes * 5) # class + bbox(x, y, w, h)
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.head(x)
        return x.view(x.size(0), num_classes, 5)

# ==================== Transform ====================
transform = transforms.Compose([
    transforms.Resize((input_size, input_size)),
    transforms.ToTensor(),
])

# ==================== DataLoader ====================
dataset = YOLODataset(fused_image_dir, label_dir, transform)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

# ==================== Training Setup ====================
model = ShuffleNetHead(num_classes).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.MSELoss()

# ==================== Training Loop ====================
def train_model(model, dataloader, optimizer, criterion, device, epochs=10):
    model.train()
    for epoch in range(epochs):
        running_loss = 0
        for images, targets in dataloader:
            images = images.to(device)

            # Pad targets to max length in batch
            max_len = max(t.shape[0] for t in targets)
            padded_targets = []
            for t in targets:
                pad = torch.zeros((max_len - t.shape[0], 5))
                padded_targets.append(torch.cat([t, pad], dim=0))
            targets = torch.stack(padded_targets).to(device)

            outputs = model(images)

            # Pad output if needed
            if outputs.shape[1] < targets.shape[1]:
                pad_size = targets.shape[1] - outputs.shape[1]
                outputs = nn.functional.pad(outputs, (0, 0, 0, pad_size), value=0)
            elif outputs.shape[1] > targets.shape[1]:
                outputs = outputs[:, :targets.shape[1], :]

            loss = criterion(outputs, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(dataloader):.4f}")

# ==================== Train ====================
train_model(model, dataloader, optimizer, criterion, device, epochs=20)

