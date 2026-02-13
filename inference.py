from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

# Load a pseudocolor thermal RGB image
img = Image.open('thermal_rgb_sample.jpg').convert('RGB')  # must be 3-channel
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])
input_tensor = transform(img).unsqueeze(0)  # add batch dimension

model = SaliencyNet()
model.eval()
with torch.no_grad():
    saliency_map = model(input_tensor)

# Display the output grayscale saliency map
plt.imshow(saliency_map.squeeze().cpu().numpy(), cmap='gray')
plt.title("Predicted Saliency Map")
plt.axis('off')
plt.show()
