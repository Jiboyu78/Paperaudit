"""Evaluation script."""
import torch

def evaluate(model, loader):
    """Compute top-1 accuracy over the evaluation split."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            predictions = model(images)
            correct += (predictions.argmax(dim=1) == labels).sum().item()
            total += labels.shape[0]
    return correct / total

def compute_accuracy(model, loader):
    """Alias kept for the reporting script."""
    return evaluate(model, loader)
