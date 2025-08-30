import pandas as pd
import os
import requests
from tqdm import tqdm

# Paths
DATA_PATH = "../data/multimodal_train.tsv"  # Adjust if needed
IMAGE_DIR = "../data/images_subset/"

# Create image folder if not exists
os.makedirs(IMAGE_DIR, exist_ok=True)

# Load the TSV
print("Loading dataset...")
df = pd.read_csv(DATA_PATH, sep="\t")

# Take first 100 rows only
df_subset = df.head(100)

# Save the subset TSV for later use
subset_path = "../data/multimodal_train_subset_100.tsv"
df_subset.to_csv(subset_path, sep="\t", index=False)
print(f"Subset saved to {subset_path}")

# The column with image URLs may vary; adjust if necessary
image_column = "image_url"  # change if your column name is different

print("Downloading images...")
for idx, row in tqdm(df_subset.iterrows(), total=len(df_subset)):
    url = row[image_column]
    filename = os.path.join(IMAGE_DIR, f"{idx}.jpg")
    
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            with open(filename, "wb") as f:
                f.write(response.content)
    except Exception as e:
        print(f"Failed to download {url}: {e}")

print(f"Downloaded {len(os.listdir(IMAGE_DIR))} images to {IMAGE_DIR}")
