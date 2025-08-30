# train.py
import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from preprocess import get_dataloaders
from model import MultimodalFakeNewsDetector

BASE = Path(__file__).resolve().parent.parent
SAVE_DIR = BASE / "models"
SAVE_DIR.mkdir(parents=True, exist_ok=True)
SAVE_PATH = SAVE_DIR / "multimodal_model.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Get loaders
train_loader, val_loader = get_dataloaders()

# Model, loss, optimizer
model = MultimodalFakeNewsDetector()
model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=2e-5)

epochs = 5  # small for testing; increase later

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    running_correct = 0
    running_total = 0

    pbar = tqdm(train_loader, desc=f"Train {epoch+1}/{epochs}")
    for batch in pbar:
        input_ids, attention_mask, images, labels = batch
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        images = images.to(device).float()
        labels = labels.to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, images=images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        preds = outputs.argmax(dim=1)
        running_correct += (preds == labels).sum().item()
        running_total += labels.size(0)

        pbar.set_postfix(loss=running_loss / (running_total or 1), acc=running_correct / (running_total or 1))

    # Validation
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for batch in val_loader:
            input_ids, attention_mask, images, labels = batch
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            images = images.to(device).float()
            labels = labels.to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, images=images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            preds = outputs.argmax(dim=1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)

    print(f"Epoch {epoch+1} Train Loss: {running_loss/len(train_loader):.4f} Train Acc: {running_correct/running_total:.4f}")
    print(f"Epoch {epoch+1} Val   Loss: {val_loss/len(val_loader):.4f} Val   Acc: {val_correct/val_total:.4f}")

# Save state_dict
torch.save(model.state_dict(), str(SAVE_PATH))
print("Model saved to:", SAVE_PATH)
