import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from dataset import PMDataset
from models import PMPredictor
from utils import save_checkpoint


# -----------------------
# Hyperparameters
# -----------------------
BATCH_SIZE = 16
LEARNING_RATE = 0.0001
EPOCHS = 50


# -----------------------
# Dataset
# -----------------------
dataset = PMDataset("datasets")

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size]
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# -----------------------
# Model
# -----------------------
model = PMPredictor()


criterion = nn.MSELoss()

optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE
)


best_loss = float("inf")


# -----------------------
# Training
# -----------------------
for epoch in range(EPOCHS):

    model.train()

    train_loss = 0

    for images, labels in train_loader:

        predictions = model(images)

        loss = criterion(predictions, labels)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    ##########################################
    # Validation
    ##########################################

    model.eval()

    val_loss = 0

    with torch.no_grad():

        for images, labels in val_loader:

            predictions = model(images)

            loss = criterion(predictions, labels)

            val_loss += loss.item()

    val_loss /= len(val_loader)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] | "
        f"Train Loss: {train_loss:.4f} | "
        f"Validation Loss: {val_loss:.4f}"
    )

    if val_loss < best_loss:

        best_loss = val_loss

        os.makedirs("models", exist_ok=True)

        save_checkpoint(
            model,
            "models/pm_predictor.pth"
        )


print("\nTraining Finished Successfully!")
        