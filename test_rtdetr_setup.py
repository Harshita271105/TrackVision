import torch
from transformers import (
    RTDetrForObjectDetection,
    RTDetrImageProcessor,
)

MODEL_NAME = "PekingU/rtdetr_r18vd"

print("Loading RT-DETR image processor...")

processor = RTDetrImageProcessor.from_pretrained(MODEL_NAME)

print("Loading RT-DETR model...")

model = RTDetrForObjectDetection.from_pretrained(MODEL_NAME)

model.eval()

print("\nModel loaded successfully!")
print("Device:", next(model.parameters()).device)
print("Parameters:", sum(p.numel() for p in model.parameters()))
print("CUDA available:", torch.cuda.is_available())