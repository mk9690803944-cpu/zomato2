from pathlib import Path
import copy

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score
from torch.utils.data import TensorDataset, DataLoader

import torch
import torch.nn as nn


class CancellationMLP(nn.Module):

    def __init__(self, input_features):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

        # He initialization
        for layer in self.modules():

            if isinstance(layer, nn.Linear):

                nn.init.kaiming_normal_(
                    layer.weight,
                    nonlinearity="relu"
                )

                nn.init.zeros_(layer.bias)

    def forward(self, x):

        return self.network(x)


def load_data():

    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    X_train = train.drop(columns=["cancelled"])
    y_train = train["cancelled"].astype(int)

    X_test = test.drop(columns=["cancelled"])
    y_test = test["cancelled"].astype(int)

    pipeline = joblib.load("models/cancel_pipeline.joblib")

    feature_builder = pipeline.named_steps["features"]
    preprocessor = pipeline.named_steps["preprocessor"]

    X_train_features = feature_builder.transform(X_train)
    X_test_features = feature_builder.transform(X_test)

    X_train_processed = preprocessor.transform(X_train_features)
    X_test_processed = preprocessor.transform(X_test_features)

    X_train_processed = np.asarray(
        X_train_processed.toarray()
        if hasattr(X_train_processed, "toarray")
        else X_train_processed,
        dtype=np.float32
    )

    X_test_processed = np.asarray(
        X_test_processed.toarray()
        if hasattr(X_test_processed, "toarray")
        else X_test_processed,
        dtype=np.float32
    )

    return (
        X_train_processed,
        y_train.to_numpy(dtype=np.float32),
        X_test_processed,
        y_test.to_numpy(dtype=np.float32)
    )

def get_training_components(y_train):

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    positive = int(np.sum(y_train == 1))
    negative = int(np.sum(y_train == 0))

    pos_weight = torch.tensor(
        [negative / positive],
        dtype=torch.float32,
        device=device
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    return device, criterion, pos_weight


def create_dataloaders(X_train, y_train):

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=42,
        stratify=y_train
    )

    train_dataset = TensorDataset(
        torch.tensor(X_fit, dtype=torch.float32),
        torch.tensor(y_fit.reshape(-1, 1), dtype=torch.float32)
    )

    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val.reshape(-1, 1), dtype=torch.float32)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=256,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=256,
        shuffle=False
    )

    return train_loader, val_loader, X_val, y_val


def train_one_epoch(model, loader, criterion, optimizer, device):

    model.train()
    total_loss = 0.0

    for X_batch, y_batch in loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        # 1. Zero gradients
        optimizer.zero_grad()

        # 2. Forward pass
        logits = model(X_batch)

        # 3. Calculate loss
        loss = criterion(logits, y_batch)

        # 4. Backward pass
        loss.backward()

        # 5. Optimizer step
        optimizer.step()

        total_loss += loss.item() * len(X_batch)

    return total_loss / len(loader.dataset)


def evaluate_model(model, loader, criterion, device):

    model.eval()
    total_loss = 0.0
    all_targets = []
    all_probabilities = []

    with torch.no_grad():

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(X_batch)

            loss = criterion(logits, y_batch)

            probabilities = torch.sigmoid(logits)

            total_loss += loss.item() * len(X_batch)

            all_targets.extend(y_batch.cpu().numpy().ravel())
            all_probabilities.extend(
                probabilities.cpu().numpy().ravel()
            )

    pr_auc = average_precision_score(
        all_targets,
        all_probabilities
    )

    return total_loss / len(loader.dataset), pr_auc


def train_with_early_stopping(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    device
):

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3
    )

    best_pr_auc = -float("inf")
    best_weights = None
    patience = 8
    epochs_without_improvement = 0
    max_epochs = 60

    history = []

    for epoch in range(1, max_epochs + 1):

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_pr_auc = evaluate_model(
            model, val_loader, criterion, device
        )

        scheduler.step(val_pr_auc)

        current_lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_pr_auc": val_pr_auc,
            "learning_rate": current_lr
        })

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val PR-AUC: {val_pr_auc:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        if val_pr_auc > best_pr_auc + 1e-6:

            best_pr_auc = val_pr_auc
            best_weights = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:

            print("EARLY STOPPING TRIGGERED AT EPOCH:", epoch)
            break

    return best_weights, history, best_pr_auc


if __name__ == "__main__":

    # Load data
    X_train, y_train, X_test, y_test = load_data()

    # Validation split
    train_loader, val_loader, X_val, y_val = create_dataloaders(
        X_train, y_train
    )

    # Device and loss
    device, criterion, pos_weight = get_training_components(y_train)

    # Model
    model = CancellationMLP(
        input_features=X_train.shape[1]
    ).to(device)

    # Parameter verification
    linear_parameters = (
        (31 * 64 + 64)
        + (64 * 32 + 32)
        + (32 * 1 + 1)
    )

    batch_norm_parameters = 64 * 2 + 32 * 2

    formula_count = linear_parameters + batch_norm_parameters
    actual_count = sum(p.numel() for p in model.parameters())

    print("FORMULA PARAMETER COUNT:", formula_count)
    print("PYTORCH PARAMETER COUNT:", actual_count)

    assert formula_count == actual_count

    # Adam optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    print("\nDEVICE:", device)
    print("POSITIVE WEIGHT:", pos_weight.item())

    # Train
    best_weights, history, best_pr_auc = train_with_early_stopping(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        device
    )

    # Save best model
    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    torch.save(
        best_weights,
        "models/cancel_mlp.pt"
    )

    print("\nBEST VALIDATION PR-AUC:", best_pr_auc)
    print("BEST MODEL SAVED: models/cancel_mlp.pt")

    # Save epoch report
    history_df = pd.DataFrame(history)

    history_df.to_markdown(
        "reports/partB_neural_challenger.md",
        index=False
    )

    # Reload into a fresh model
    reloaded_model = CancellationMLP(
        input_features=X_train.shape[1]
    ).to(device)

    reloaded_model.load_state_dict(
        torch.load(
            "models/cancel_mlp.pt",
            map_location=device,
            weights_only=True
        )
    )

    model.load_state_dict(best_weights)

    model.eval()
    reloaded_model.eval()

    X_val_tensor = torch.tensor(
        X_val,
        dtype=torch.float32,
        device=device
    )

    with torch.no_grad():

        original_logits = model(X_val_tensor)
        reloaded_logits = reloaded_model(X_val_tensor)

    max_difference = torch.max(
        torch.abs(original_logits - reloaded_logits)
    ).item()

    print("\nCHECKPOINT RELOAD VERIFICATION")
    print("Maximum logit difference:", max_difference)

    assert max_difference <= 1e-6

    print("CHECKPOINT RELOAD: PASSED")


        # TASK 21: TEST SET COMPARISON

    import json
    from sklearn.metrics import (
        average_precision_score,
        precision_score,
        recall_score,
        confusion_matrix
    )

    # Load Stage 2 threshold and cost settings
    with open("models/cancel_threshold.json", "r") as f:
        threshold_config = json.load(f)

    threshold = threshold_config["threshold"]
    fn_cost = threshold_config["false_negative_cost_inr"]
    fp_cost = threshold_config["false_positive_cost_inr"]

    # Stage 2 Logistic Regression predictions
    stage2_pipeline = joblib.load("models/cancel_pipeline.joblib")
    test_df = pd.read_csv("data/test.csv")
    X_test_raw = test_df.drop(columns=["cancelled"])

    stage2_probabilities = stage2_pipeline.predict_proba(X_test_raw)[:, 1]

    # Neural network predictions
    reloaded_model.eval()
    X_test_tensor = torch.tensor(
        X_test, dtype=torch.float32, device=device
    )

    with torch.no_grad():
        nn_logits = reloaded_model(X_test_tensor)
        nn_probabilities = torch.sigmoid(nn_logits).cpu().numpy().ravel()

    # Calculate metrics
    results = []

    for model_name, probabilities in [
        ("Stage 2 Logistic Regression", stage2_probabilities),
        ("Neural Network", nn_probabilities)
    ]:
        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(y_test, predictions, zero_division=0)
        recall = recall_score(y_test, predictions, zero_division=0)
        pr_auc = average_precision_score(y_test, probabilities)

        tn, fp, fn, tp = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).ravel()

        cost_per_1000 = (
            (fp * fp_cost + fn * fn_cost) / len(y_test)
        ) * 1000

        results.append({
            "Model": model_name,
            "PR-AUC": round(pr_auc, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "Cost per 1000 orders (INR)": round(cost_per_1000, 2)
        })

    comparison_df = pd.DataFrame(results)

    print("\nTASK 21: TEST SET COMPARISON")
    print(comparison_df.to_string(index=False))