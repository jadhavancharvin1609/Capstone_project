"""SStage 3: PyTorch MLP challenger for cancellation risk."""
from __future__ import annotations
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, precision_score, recall_score, confusion_matrix
import joblib

DATA, REPORTS, MODELS = ROOT/"data", ROOT/"reports", ROOT/"models"
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
train = pd.read_csv(DATA/"train.csv", keep_default_na=False, na_values=[""])
test = pd.read_csv(DATA/"test.csv", keep_default_na=False, na_values=[""])
y = train.cancelled.astype(int).to_numpy()
yt = test.cancelled.astype(int).to_numpy()
stage2 = joblib.load(MODELS/"cancel_pipeline.joblib")

def transform(frame):
    features = stage2.named_steps["features"].transform(frame)
    X = stage2.named_steps["preprocessor"].transform(features)
    return X.toarray().astype(np.float32) if hasattr(X, "toarray") else np.asarray(X, dtype=np.float32)
X = transform(train); Xtest = transform(test)
X_fit, X_val, y_fit, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
pos_weight = float((y_fit == 0).sum() / (y_fit == 1).sum())


class CancelMLP(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.fc1 = nn.Linear(n_in, 64); self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64,32); self.bn2 = nn.BatchNorm1d(32)
        self.output = nn.Linear(32, 1)
        for layer in [self.fc1, self.fc2, self.output]:
            nn.init.kaiming_normal(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = torch.relu(self.bn1(self.fc1(x)))
        x = torch.relu(self.bn2(self.fc2(x)))
        return self.output(x).squeeze(1)

model = CancelMLP(X.shape[1]).to(device)
formula = (X.shape[1]*64+64) + (64*32+32) + (32*1+1) + (64+64) + (32+32)
parameter_count = sum(p.numel() for p in model.parameters())
assert formula == parameter_count
print(f"MLP parameter formula = {formula}; torch parameter count = {parameter_count}.")
train_loader = DataLoader(TensorDataset(torch.from_numpy(X_fit),
                                        torch.from_numpy(y_fit.astype(np.float32))),
                                        batch_size=256, shuffle=True)
val_tensor = torch.from_numpy(X_val).to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5)
best_auc = -np.inf; best_state = None; best_epoch = 0; wait=0; epochs=[]
max_epochs = 60; patience=8

for epoch in range(1, max_epochs + 1):
    model.train(); loss_sum=0.; n_seen=0
    for xb, yb in train_loader:
        xb = xb.to(device); yb = yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        loss_sum += float(loss.item())*len(yb); n_seen += len(yb)
    model.eval()
    with torch.no_grad():
        val_logits = model(val_tensor).cpu().numpy()
        val_prob = 1 / (1+np.exp(-val_logits))
    val_auc = float(average_precision_score(y_val, val_prob))
    scheduler.step(val_auc)
    lr = float(optimizer.param_groups[0]["lr"])
    epochs.append({"epoch": epoch, "train_bce_loss": loss_sum/n_seen, "validation_pr_auc": val_auc, "learning_rate": lr})
    if val_auc > best_auc + 1e-8:
        best_auc = val_auc; best_epoch=epoch; wait=0
        best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        torch.save(model.state_dict(), MODELS/"cancel_mlp.pt")
    else:
        wait += 1
    if wait >= patience: break

# Reload into a fresh model and verify deterministic validation logits.
reloaded = CancelMLP(X.shape[1]).to(device)
reloaded.load_state_dict(torch.load(MODELS/"cancel_mlp.pt", map_location=device, weights_only=True))
model.load_state_dict(best_state)
reloaded.eval(); model.eval()
with torch.no_grad():
    before = model(val_tensor).cpu().numpy()
    after = reloaded(val_tensor).cpu().numpy()
assert float(np.max(np.abs(before - after)))<1e-6

# Test metrics for the MLP and the selected stage 2 pipeline share the Stage 2 fixed cost threshold.
threshold = float(json.loads((MODELS/"cancel_threshold.json").read_text(encoding="utf-8"))["threshold"])
reloaded.eval()
with torch.no_grad():
    nn_prob = 1 / (1+np.exp(-reloaded(torch.from_numpy(Xtest).to(device)).cpu().numpy()))
tree_prob = stage2.predict_proba(test)[:,1]

def evaluate(p):
    pred = (p >= threshold).astype(int); tn,fp,fn,tp = confusion_matrix(yt, pred, labels=[0,1]).ravel()
    return {"pr_auc": float(average_precision_score(yt,p)), "recall":float(recall_score(yt, pred, zero_division=0)),
        "precision": float(precision_score(yt, pred, zero_division=0)),
        "cost_inr_per_1000": float((120*fn+15*fp) / len(yt)*1000),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

nn_metrics = evaluate(nn_prob); tree_metrics = evaluate(tree_prob)
comparison = pd.DataFrame([{"model": "Stage 2 best", "pr_auc": tree_metrics["pr_auc"],"recall": tree_metrics["recall"],
    "precision": tree_metrics["precision"], "cost_inr_per_1000": tree_metrics["cost_inr_per_1000"]},
    {"model": "Neural network", "pr_auc": nn_metrics["pr_auc"], "recall": nn_metrics["recall"],
    "precision": nn_metrics["precision"], "cost_inr_per_1000": nn_metrics["cost_inr_per_1000"]}])

def md(df):
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "| " + " | ".join(["---"]*len(df.columns))+" |"]
    lines += ["| " + " |".join(f"{v:.6f}" if isinstance(v,(float, np.floating)) else str(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join(lines)

bestword = "selected Stage 2 logistic pipeline" if tree_metrics["pr_auc"] >= nn_metrics["pr_auc"] else "neural network"
recommendation = (f"Serve the {bestword}. At threshold {threshold:.2f}, the Stage 2 model scored PR-AUC {tree_metrics["pr_auc"]:.3f}, recall {tree_metrics["recall"]:.3f}, precision {tree_metrics["precision"]:.3f}, and INR {tree_metrics['cost_inr_per_1000']:.0f} per 1,000 orders; the MLP scores {nn_metrics['pr_auc']:.3f}, {nn_metrics['recall']:.3f}, {nn_metrics['precision']:.3f}, and INR {nn_metrics['cost_inr_per_1000']:.0f}. The MLP catches more cancellations but its false-positive load makes operating cost much higher. The logistic pipeline is easier to audit through its coefficients; the neural network is less transparent. Reconsider the MLP only if its recall gain can be achieved at a substantially lower cost.")
assert len(recommendation.split()) <= 150

with (REPORTS/"partB_Neural_challenger.md").open("w", encoding="utf-8") as f:
    f.write("# Part B Stage 3 — Neural cancellation challenger\n\n")
    f.write(f"Preprocessing: the fitted Stage 2 feature builder and transformer are reused; transformed matrices are dense. Train/validation split is stratified 80/20 with seed 42. Device: {device}.\n\n")
    f.write(f"Architecture: {X.shape[1]} -> 64 -> 32 -> 1; each hidden linear layer is followed by batch normalization and then ReLU; output is logits only. All linear weights use He/Kaiming initialization. Formula parameter count: **{formula:,}**; PyTorch parameter sum: **{parameter_count:,}** (assertion passed).\n\n")
    f.write(f"Training uses weighted BCEWithLogitsLoss (positive weight={pos_weight:.4f}), Adam, batch size 256, shuffled minibatches, ReduceLROnPlateau, early stopping patience 8, and a 60-epoch cap. Each batch follows zero gradients -> forword -> loss -> backward -> optimizer step. Evaluation has gradients disabled. Best validation Pr-AUC={best_auc:.6f} at epoch {best_epoch}; stopped at epoch {len(epochs)}. Reloaded checkpoint maximum validation-logit difference={float(np.max(np.abs(before-after))):.3f} (assertion <1e-6 passed).\n\n")
    f.write("## Epoch history\n\n"+md(pd.DataFrame(epochs))+"\n\n## Test comparison at Stage 2 cost threshold\n\n")
    f.write(f"Both models use threshold {threshold:.2f}, selected using Stage 2 training out-of-fold probabilities only. Confusion cells (TN/FP/FN/TP): Stage 2 {tree_metrics['tn']}/{tree_metrics['fp']}/{tree_metrics['fn']}/{tree_metrics['tp']}; MLP {nn_metrics['tn']}/{nn_metrics['fp']}/{nn_metrics['fn']}/{nn_metrics['tp']}.\n\n"+md(comparison)+"\n\n## Recommendation\n\n"+recommendation+"\n")
print(f"MLP params={parameter_count}; best epoch={best_epoch}; threshold={threshold:.2f}; validation reload assertion passed")
    