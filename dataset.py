import os
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset


class PMDataset(Dataset):

    def __init__(self, image_folder):
        # Store the folder path
        self.image_folder = image_folder

        self.images = []
        for image in os.listdir(image_folder):
            parts = image.split("@")
            if len(parts) != 3:
                continue
            if parts[1] == "None":
                continue
            if parts[2].replace(".jpg", "") == "None":
                continue

            self.images.append(image)

            print(f"Loaded {len(self.images)} valid images")

    def __len__(self):
        # Return the total number of images
        return len(self.images)

    def __getitem__(self, idx):

        # Get the image filename
        image_name = self.images[idx]

        # Create the complete image path
        image_path = os.path.join(self.image_folder, image_name)

        # Open the image
        image = Image.open(image_path)

        # Resize the image
        image = image.resize((224, 224))

        # Convert image to NumPy array
        img_array = np.array(image)

        # Convert NumPy array to PyTorch tensor
        image_tensor = torch.from_numpy(img_array).float()

        # Convert from (H, W, C) to (C, H, W)
        image_tensor = image_tensor.permute(2, 0, 1)

        image_tensor = image_tensor / 255.0

        # ---------- Extract Labels ----------

        parts = image_name.split("@")
        print(image_name)
        print(parts)

        pm25 = float(parts[1])

        pm10 = float(parts[2].split(".")[0])

        label = torch.tensor(
            [pm25, pm10],
            dtype=torch.float32
        )

        return image_tensor, label
