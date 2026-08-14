import os
import sys
import torch
import numpy as np
from PIL import Image

from models import PMPredictor
from utils import load_checkpoint


# -----------------------------
# Check command line argument
# -----------------------------
if len(sys.argv) != 2:
    print("Usage: python predict.py <image_path>")
    exit()

image_path = sys.argv[1]

if not os.path.exists(image_path):
    print("Error: Image not found!")
    exit()


# -----------------------------
# Load Model
# -----------------------------
model = PMPredictor()

model = load_checkpoint(
    model,
    "models/pm_predictor.pth"
)

model.eval()


# -----------------------------
# Load Image
# -----------------------------
image = Image.open(image_path).convert("RGB")

image = image.resize((224, 224))

image = np.array(image)

image = torch.from_numpy(image).float()

image = image.permute(2, 0, 1)

image = image / 255.0

image = image.unsqueeze(0)


# -----------------------------
# Prediction
# -----------------------------
with torch.no_grad():

    prediction = model(image)

prediction = torch.clamp(prediction, min=0)

pm25 = prediction[0][0].item()
pm10 = prediction[0][1].item()


# -----------------------------
# Display Results
# -----------------------------
print("=" * 40)
print("Estimated Air Pollution Levels")
print("=" * 40)
print(f"PM2.5 : {pm25:.2f} µg/m³")
print(f"PM10  : {pm10:.2f} µg/m³")
print("=" * 40)