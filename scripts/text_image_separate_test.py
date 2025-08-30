# text_image_separate_test.py
from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from transformers import BertTokenizer, BertModel
from torchvision import models, transforms

# ===== Paths =====
BASE = Path(__file__).resolve().parent.parent
DATA_PATH = BASE / "data" / "multimodal_train_subset_100.tsv"
IMAGE_DIR = BASE / "data" / "images_subset"
RESULTS_PATH = BASE / "results_text_image.xlsx"

# ===== Device =====
device = torch.device("cpu")

# ===== Load dataset =====
df = pd.read_csv(DATA_PATH, sep="\t")

# Only keep indices where we have images 1 to 39
indices = list(range(1, 99))

# ===== Text model =====
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
bert = BertModel.from_pretrained("bert-base-uncased").to(device)
text_classifier = nn.Linear(bert.config.hidden_size, 2).to(device)  # 2-way classification

# ===== Image model =====
resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
resnet.fc = nn.Linear(resnet.fc.in_features, 2)  # change output to 2 classes
resnet = resnet.to(device)

# ===== Image transforms =====
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ===== Evaluation mode =====
bert.eval()
text_classifier.eval()
resnet.eval()

# ===== Tracking results =====
results = []

correct_text = 0
correct_img = 0

with torch.no_grad():
    for idx in indices:
        text = df.loc[idx, "clean_title"]
        true_label = int(df.loc[idx, "2_way_label"])
        img_path = IMAGE_DIR / f"{idx}.jpg"

        # --- Text-only prediction ---
        enc = tokenizer(text, padding="max_length", truncation=True,
                        max_length=32, return_tensors="pt").to(device)
        bert_out = bert(**enc).pooler_output
        text_logits = text_classifier(bert_out)
        text_pred = text_logits.argmax(dim=1).item()

        # --- Image-only prediction ---
        if img_path.exists():
            img = Image.open(img_path).convert("RGB")
            img_t = image_transform(img).unsqueeze(0).to(device)
            img_logits = resnet(img_t)
            img_pred = img_logits.argmax(dim=1).item()
        else:
            img_pred = None

        # Count accuracy
        if text_pred == true_label:
            correct_text += 1
        if img_pred is not None and img_pred == true_label:
            correct_img += 1

        results.append({
            "Index": idx,
            "Text": text,
            "True Label": true_label,
            "Text Prediction": text_pred,
            "Image Prediction": img_pred
        })

        print(f"[{idx}] True: {true_label} | Text pred: {text_pred} | Image pred: {img_pred}")

# ===== Accuracy =====
text_acc = correct_text / len(indices)
img_acc = correct_img / len(indices)

print(f"\nText-only accuracy: {text_acc:.2f}")
print(f"Image-only accuracy: {img_acc:.2f}")

# ===== Save results =====
pd.DataFrame(results).to_excel(RESULTS_PATH, index=False)
print(f"Results saved to {RESULTS_PATH}")
