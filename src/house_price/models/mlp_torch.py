"""Train and evaluate an MLP regression model with PyTorch."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt


# 1. Reproducibility
RANDOM_STATE = 42
torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


# 2. Create the MLP model
class MLPTorchRegressorModel(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_layer_sizes=(32, 16),
        activation=nn.ReLU,
    ):
        super().__init__()

        layers = []
        layer_sizes = (input_size, *hidden_layer_sizes)

        # Hidden Dense layers and their activation functions.
        for in_features, out_features in zip(
            layer_sizes[:-1],
            layer_sizes[1:],
        ):
            layers.append(nn.Linear(in_features, out_features))
            layers.append(activation())

        # One linear output for regression.
        layers.append(nn.Linear(layer_sizes[-1], 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# 3. Train the model
def train_mlp_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    epochs=100,
    batch_size=32,
    learning_rate=0.001,
):
    """Train the network and record MSE and MAE for each epoch."""

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    y_val = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1)

    train_data = TensorDataset(X_train, y_train)
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
    )

    # MSE is the loss optimized during training.
    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    history = {
        "train_mse": [],
        "train_mae": [],
        "val_mse": [],
        "val_mae": [],
    }

    for epoch in range(epochs):
        model.train()

        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()

            predictions = model(X_batch)
            loss = loss_function(predictions, y_batch)

            loss.backward()
            optimizer.step()

        # Measure train and validation metrics after each epoch.
        train_mse, train_mae = calculate_regression_metrics(model, X_train, y_train)
        val_mse, val_mae = calculate_regression_metrics(model, X_val, y_val)

        history["train_mse"].append(train_mse)
        history["train_mae"].append(train_mae)
        history["val_mse"].append(val_mse)
        history["val_mae"].append(val_mae)

        print(
            f"Epoch {epoch + 1:3d}/{epochs} | "
            f"Train MSE: {train_mse:.4f} | "
            f"Train MAE: {train_mae:.4f} | "
            f"Validation MSE: {val_mse:.4f} | "
            f"Validation MAE: {val_mae:.4f}"
        )

    return history


# 4. Calculate MSE and MAE
def calculate_regression_metrics(model, X, y):
    """Return mean squared error and mean absolute error."""

    model.eval()

    with torch.no_grad():
        predictions = model(X)
        mse = nn.functional.mse_loss(predictions, y).item()
        mae = nn.functional.l1_loss(predictions, y).item()

    return mse, mae
