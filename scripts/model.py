# model.py
import torch.nn as nn
import torch
from transformers import BertModel
from torchvision import models

class MultimodalFakeNewsDetector(nn.Module):
    def __init__(self, text_model_name="bert-base-uncased", proj_dim=256, num_classes=2):
        super().__init__()
        # Text branch: BERT
        self.text_model = BertModel.from_pretrained(text_model_name)
        txt_hidden = self.text_model.config.hidden_size
        self.text_proj = nn.Sequential(
            nn.Linear(txt_hidden, proj_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        # Image branch: ResNet18
        self.image_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_feats = self.image_model.fc.in_features
        self.image_model.fc = nn.Sequential(
            nn.Linear(in_feats, proj_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(proj_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, num_classes)
        )

    def forward(self, input_ids, attention_mask, images):
        # Text forward (use pooler_output)
        txt_out = self.text_model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        if hasattr(txt_out, "pooler_output") and txt_out.pooler_output is not None:
            txt_feat = txt_out.pooler_output
        else:
            txt_feat = txt_out.last_hidden_state[:, 0, :]
        txt_proj = self.text_proj(txt_feat)

        # Image forward
        img_proj = self.image_model(images)

        # Combine and classify
        combined = torch.cat([txt_proj, img_proj], dim=1)
        logits = self.classifier(combined)
        return logits
