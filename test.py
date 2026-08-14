import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import r2_score

from dataset import PMDataset
from models import PMPredictor


dataset = PMDataset("datasets")

train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

_, test_dataset = random_split(dataset, [train_size, test_size])

test_loader = DataLoader(
    test_dataset,
    batch_size=4,
    shuffle=False
)

model = PMPredictor()

model.load_state_dict(torch.load("models/pm_predictor.pth"))

model.eval()

criterion = nn.MSELoss()

test_loss = 0

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        predictions = model(images)

        loss = criterion(predictions, labels)

        test_loss += loss.item()

        all_predictions.extend(predictions.numpy())

        all_labels.extend(labels.numpy())

test_loss /= len(test_loader)

mae = mean_absolute_error(all_labels, all_predictions)

rmse = root_mean_squared_error(
    all_labels,
    all_predictions
)

r2 = r2_score(all_labels, all_predictions)

print("=" * 50)
print(f"Test Loss : {test_loss:.4f}")
print(f"MAE       : {mae:.4f}")
print(f"RMSE      : {rmse:.4f}")
print(f"R² Score  : {r2:.4f}")
print("=" * 50)