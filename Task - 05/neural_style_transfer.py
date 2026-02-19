import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Image loader
loader = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor()
])

def load_image(path):
    image = Image.open(path).convert("RGB")
    image = loader(image).unsqueeze(0)
    return image.to(device)

# Load images
content_img = load_image("content.jpg")
style_img = load_image("style.jpg")


# Load pretrained VGG19
vgg = models.vgg19(pretrained=True).features.to(device).eval()

# Choose layers
content_layers = ['21']
style_layers = ['0','5','10','19','28']

def get_features(image, model):
    features = {}
    x = image
    for name, layer in model._modules.items():
        x = layer(x)
        if name in content_layers:
            features['content'] = x
        if name in style_layers:
            features[name] = x
    return features

def gram_matrix(tensor):
    b, c, h, w = tensor.size()
    tensor = tensor.view(c, h*w)
    return torch.mm(tensor, tensor.t())

# Extract features
content_features = get_features(content_img, vgg)
style_features = get_features(style_img, vgg)

# 🔥 DETACH CONTENT FEATURES
content_features['content'] = content_features['content'].detach()

# 🔥 DETACH STYLE FEATURES
for layer in style_layers:
    style_features[layer] = style_features[layer].detach()


# Calculate style gram matrices
style_grams = {layer: gram_matrix(style_features[layer]) for layer in style_layers}

# Create target image
target = content_img.clone().detach().requires_grad_(True).to(device)



optimizer = optim.Adam([target], lr=0.003)

content_weight = 1e4
style_weight = 1e2

steps = 150

for step in range(steps):

    target_features = get_features(target, vgg)

    content_loss = torch.mean((target_features['content'] - content_features['content'])**2)

    style_loss = 0
    for layer in style_layers:
        target_feature = target_features[layer]
        target_gram = gram_matrix(target_feature)
        style_gram = style_grams[layer]
        _, c, h, w = target_feature.shape
        style_loss += torch.mean((target_gram - style_gram)**2) / (c*h*w)

    total_loss = content_weight*content_loss + style_weight*style_loss

    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()

    if step % 50 == 0:
        print(f"Step {step}, Loss: {total_loss.item()}")


# Save result
final_img = target.clone().detach().cpu().squeeze()
final_img = transforms.ToPILImage()(final_img)
final_img.save("neural_output.jpg")

print("Neural Style Transfer Completed!")
