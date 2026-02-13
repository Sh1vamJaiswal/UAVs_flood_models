import os
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

# 🔁 Path to your dataset folder
image_folder = 'data/'
output_folder = 'outputs/'

os.makedirs(output_folder, exist_ok=True)

# Image transform
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

# Load model
model = SaliencyNet()
model.eval()

# 🔄 Loop through images
for filename in os.listdir(image_folder):
    if filename.endswith(".jpg") or filename.endswith(".png"):
        image_path = os.path.join(image_folder, filename)
        img = Image.open(image_path).convert('RGB')
        input_tensor = transform(img).unsqueeze(0)

        with torch.no_grad():
            saliency_map = model(input_tensor)

        # Save the saliency map as grayscale image
        output_image = (saliency_map.squeeze().cpu().numpy() * 255).astype('uint8')
        output_path = os.path.join(output_folder, filename)
        Image.fromarray(output_image).save(output_path)

        print(f"Saved saliency map: {output_path}")
