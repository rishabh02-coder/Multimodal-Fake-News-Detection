# test_model.py
import random
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image
import pandas as pd
from transformers import BertTokenizer
from torchvision import transforms

from model import MultimodalFakeNewsDetector

# ====== Paths ======
BASE = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE / "models" / "multimodal_model.pth"
DATA_PATH = BASE / "data" / "multimodal_train_subset_100.tsv"
IMAGE_DIR = BASE / "data" / "images_subset"

# ====== Load dataset ======
df = pd.read_csv(DATA_PATH, sep="\t")

# Pick random index between 0 and 49 (since you have 50 images)
idx = random.randint(0, 99)

# Get actual text & label from dataset
text = df.loc[idx, "clean_title"]
true_label = df.loc[idx, "2_way_label"]  # 0 = real, 1 = fake
img_path = IMAGE_DIR / f"{idx}.jpg"

print(f"Testing sample index: {idx}")
print(f"Text from dataset: {text}")
print(f"True label: {'REAL (0)' if true_label == 0 else 'FAKE (1)'}")
print(f"Image path: {img_path}")

# ====== Tokenizer & transform ======
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ====== Load model ======
model = MultimodalFakeNewsDetector()
state = torch.load(str(MODEL_PATH), map_location="cpu")
model.load_state_dict(state)
model.eval()

# ====== Prepare inputs ======
enc = tokenizer(text, padding="max_length", truncation=True, max_length=32, return_tensors="pt")
input_ids = enc["input_ids"]
attention_mask = enc["attention_mask"]

img = Image.open(img_path).convert("RGB")
img_t = image_transform(img).unsqueeze(0)

# ====== Predict ======
with torch.no_grad():
    logits = model(input_ids, attention_mask, img_t)
    probs = F.softmax(logits, dim=1)  # convert to probabilities
    pred = probs.argmax(dim=1).item()

print(f"Predicted label: {'REAL (0)' if pred == 0 else 'FAKE (1)'}")
print(f"Probabilities -> REAL (0): {probs[0][0]:.4f}, FAKE (1): {probs[0][1]:.4f}")
