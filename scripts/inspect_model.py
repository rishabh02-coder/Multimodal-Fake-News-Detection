import torch
from model import MultimodalFakeNewsDetector  # or your model class

# Recreate the model structure
model = MultimodalFakeNewsDetector()

# Load the saved weights
model.load_state_dict(torch.load("../scripts/multimodal_model.pth", map_location=torch.device('cpu')))

# Put model in evaluation mode
model.eval()

print(model)
