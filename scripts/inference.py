import torch
from transformers import BertTokenizer
from PIL import Image
from torchvision import transforms
import os
from model import MultimodalFakeNewsDetector  # make sure your model is saved in model.py

# Load tokenizer and device
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Image preprocessing (same as training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Load trained model
def load_model(model_path=os.path.join("..", "models", "multimodal_model.pth")):
    model = MultimodalFakeNewsDetector()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model


# Prediction function
def predict(text, image_path, model):
    # Text preprocessing
    encoding = tokenizer(
        text, truncation=True, padding="max_length", max_length=128, return_tensors="pt"
    )
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    # Image preprocessing
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    # Run model
    with torch.no_grad():
        outputs = model(input_ids, attention_mask, image_tensor)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]

    return probs  # returns [prob_real, prob_fake]
