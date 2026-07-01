import os
os.system('pip install timm -q')
os.environ["HF_HUB_OFFLINE"] = "1"

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

LABEL = ['cloudy', 'rainy', 'snowy', 'sunny']
IMG_SIZE = 224
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class WeatherClassifier(nn.Module):
    def __init__(self, model_name, num_classes):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=num_classes)

    def forward(self, x):
        return self.backbone(x)


def _load_model():
    model = WeatherClassifier("convnextv2_tiny.fcmae_ft_in22k_in1k", 4)
    model.load_state_dict(torch.load("./results/weather_model.pth",
                          map_location="cpu", weights_only=True))
    model.eval()
    return model


model = _load_model()


def predict(X):
    X = cv2.cvtColor(X, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    X = torch.from_numpy(X).permute(2, 0, 1).unsqueeze(0)
    X = F.interpolate(X, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    X = (X - _MEAN) / _STD

    X_flip = torch.flip(X, dims=[3])
    with torch.no_grad():
        logits = (model(X) + model(X_flip)) / 2.0
    return LABEL[int(logits.argmax(dim=1).item())]
