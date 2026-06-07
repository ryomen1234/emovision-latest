import torch 
from PIL import Image 
from pathlib import Path

from src.transform.transform import get_transform

img_path = Path("data/raw/test/angry/im0.png")

if not img_path.exists():
    raise FileNotFoundError("File not found")

transform = get_transform()

image = Image.open(img_path).convert("RGB")
image = transform(image)
image.unsqueeze(0)

print(type(image))
print(image.shape)
print(image)