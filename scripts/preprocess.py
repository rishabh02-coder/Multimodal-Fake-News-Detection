# preprocess.py
from pathlib import Path
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import BertTokenizer
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent.parent
DATA_PATH = BASE / "data" / "multimodal_train_subset_100.tsv"
IMAGE_DIR = BASE / "data" / "images_subset"

# Config (change if needed)
BATCH_SIZE = 4
MAX_LEN = 32  # BERT token length
RANDOM_STATE = 42

# Tokenizer and image transform (shared)
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Load dataframe once
df_full = pd.read_csv(DATA_PATH, sep="\t")

class MultimodalDataset(Dataset):
    """
    Returns a tuple: (input_ids, attention_mask, image_tensor, label)
    Images are expected to be named by row index: 0.jpg, 1.jpg, ...
    """
    def __init__(self, dataframe, image_dir, tokenizer, transform=None, max_len=32):
        self.df = dataframe.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.tokenizer = tokenizer
        self.transform = transform
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Text (clean_title preferred)
        text = row.get("clean_title") if pd.notna(row.get("clean_title")) else row.get("title", "")
        encoding = self.tokenizer(
            str(text),
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )
        input_ids = encoding["input_ids"].squeeze(0)        # shape (max_len,)
        attention_mask = encoding["attention_mask"].squeeze(0)

        # Image: expect files like "0.jpg", "1.jpg" etc.
        img_path = self.image_dir / f"{idx}.jpg"
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            # fallback black image if missing
            img = Image.new("RGB", (224, 224), (0, 0, 0))

        if self.transform:
            img = self.transform(img)  # (3, 224, 224)

        # Label
        label = int(row.get("2_way_label", 0))

        return input_ids, attention_mask, img, torch.tensor(label, dtype=torch.long)

def get_dataloaders(batch_size=BATCH_SIZE, test_size=0.2):
    """
    Returns: train_loader, val_loader
    Uses stratified split if label present.
    """
    df = df_full.copy()
    if "2_way_label" in df.columns:
        try:
            train_df, val_df = train_test_split(df, test_size=test_size, random_state=RANDOM_STATE,
                                                stratify=df["2_way_label"])
        except Exception:
            train_df = df.sample(frac=1 - test_size, random_state=RANDOM_STATE)
            val_df = df.drop(train_df.index)
    else:
        train_df = df.sample(frac=1 - test_size, random_state=RANDOM_STATE)
        val_df = df.drop(train_df.index)

    train_ds = MultimodalDataset(train_df, IMAGE_DIR, tokenizer, transform=image_transform, max_len=MAX_LEN)
    val_ds = MultimodalDataset(val_df, IMAGE_DIR, tokenizer, transform=image_transform, max_len=MAX_LEN)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader
