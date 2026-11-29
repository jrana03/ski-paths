"""Training loop for the movement predictor. Learning step 5.4."""

from __future__ import annotations

import copy
import csv
from pathlib import Path

import torch

from .model import TrajectoryTransformer


def gaussian_negative_log_likelihood(means, log_variances, targets):
    """Penalize both wrong predictions and misjudged uncertainty.

    For each predicted coordinate the model states a mean m and a variance v.
    The negative log-likelihood of the true value t under that Gaussian is
        0.5 * ((t - m)^2 / v + log v)       (plus a constant, dropped)
    - The first term punishes errors, scaled by the stated uncertainty:
      being wrong while claiming to be sure costs a lot.
    - The second term punishes claiming huge uncertainty just to be safe.
    The best v for a given error is exactly v = (t - m)^2, so the model learns
    to predict how wrong it usually is. Plain squared error cannot teach that.
    """
    variances = torch.exp(log_variances)
    return 0.5 * ((targets - means) ** 2 / variances + log_variances).mean()


def displacement_errors(means, targets) -> tuple:
    """Return (ADE, FDE) in meters for a batch, as Python floats. See evaluation/prediction_metrics.py."""
    distances = torch.linalg.norm(means - targets, dim=-1)  # B x F
    return distances.mean().item(), distances[:, -1].mean().item()


def overfit_tiny_batch(model, past, future, steps: int, learning_rate: float) -> tuple:
    """Train a throwaway copy on one small batch until it memorizes it; return (first loss, last loss).

    The standard first check on any training loop: a model that cannot even
    memorize 16 examples has a bug (wrong shapes, a detached tensor, a bad
    learning rate), and there is no point training it on everything.
    """
    model = copy.deepcopy(model).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        means, log_variances = model(past)
        loss = gaussian_negative_log_likelihood(means, log_variances, future)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses[0], losses[-1]


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    """Average loss, ADE and FDE over a whole DataLoader, weighted by batch size."""
    model.eval()
    totals = {"loss": 0.0, "ade": 0.0, "fde": 0.0}
    count = 0
    for past, future in loader:
        past, future = past.to(device), future.to(device)
        means, log_variances = model(past)
        ade, fde = displacement_errors(means, future)
        n = len(past)
        totals["loss"] += gaussian_negative_log_likelihood(means, log_variances, future).item() * n
        totals["ade"] += ade * n
        totals["fde"] += fde * n
        count += n
    return {key: value / max(count, 1) for key, value in totals.items()}


def train_model(train_data, validation_data, config: dict, checkpoint_path, log_path=None) -> list:
    """Train the model, saving the best version (lowest validation ADE) to checkpoint_path.

    train_data and validation_data are TrajectoryDatasets. Returns the
    per-epoch history (also written to log_path as CSV, for plotting curves).

    Early stopping: after every epoch, measure validation ADE. Keep the best
    weights; stop when patience epochs pass without improvement. On a small
    dataset the training loss keeps falling long after the model has started
    memorizing, and the validation curve is the only honest signal.
    """
    from torch.utils.data import DataLoader

    settings = config["prediction"]
    training = settings.get("training", {})
    seed = int(settings.get("seed", 0))
    torch.manual_seed(seed)  # Same seed -> same initial weights and batch order -> repeatable runs
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = int(training.get("batch_size", 32))
    learning_rate = float(training.get("learning_rate", 1e-3))

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    validation_loader = DataLoader(validation_data, batch_size=256)
    model = TrajectoryTransformer(config).to(device)

    # 1. Sanity check before spending time on real training.
    tiny_past, tiny_future = next(iter(DataLoader(train_data, batch_size=16)))
    first, last = overfit_tiny_batch(model, tiny_past.to(device), tiny_future.to(device),
                                     int(training.get("overfit_steps", 300)), learning_rate)
    print(f"Overfit check on 16 windows: loss {first:.3f} -> {last:.3f}")
    if last >= first:
        raise RuntimeError("The model could not memorize a tiny batch; fix the model or loss before training")

    # 2. Real training. AdamW = Adam with weight decay, a mild pull of weights toward zero that reduces overfitting.
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                  weight_decay=float(training.get("weight_decay", 1e-4)))
    patience = int(training.get("patience", 20))
    best_ade, best_epoch, history = float("inf"), -1, []
    for epoch in range(int(training.get("max_epochs", 200))):
        model.train()  # train() turns dropout on
        running, seen = 0.0, 0
        for past, future in train_loader:
            past, future = past.to(device), future.to(device)
            optimizer.zero_grad()  # Gradients add up across calls unless cleared
            means, log_variances = model(past)
            loss = gaussian_negative_log_likelihood(means, log_variances, future)
            loss.backward()  # Backpropagation: gradient of the loss for every weight
            # Clip very large gradients so one strange window cannot throw the weights far off.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += loss.item() * len(past)
            seen += len(past)

        validation = evaluate(model, validation_loader, device)
        history.append({"epoch": epoch, "train_loss": running / seen, "val_loss": validation["loss"],
                        "val_ade_m": validation["ade"], "val_fde_m": validation["fde"]})
        if validation["ade"] < best_ade:
            best_ade, best_epoch = validation["ade"], epoch
            Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
            # Save the weights plus the settings needed to rebuild the same model shape.
            torch.save({"state_dict": model.state_dict(), "prediction_config": settings, "epoch": epoch},
                       checkpoint_path)
        if epoch % 10 == 0:
            print(f"epoch {epoch:3d}  train loss {running / seen:7.3f}  val loss {validation['loss']:7.3f}  "
                  f"val ADE {validation['ade']:.2f} m  FDE {validation['fde']:.2f} m")
        if epoch - best_epoch >= patience:
            print(f"Early stop: no improvement for {patience} epochs")
            break

    print(f"Best validation ADE {best_ade:.2f} m at epoch {best_epoch}; saved {checkpoint_path}")
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
    return history
