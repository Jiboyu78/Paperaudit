"""Data pipeline."""
from torchvision import transforms
from torchvision.datasets import ImageFolder

DATASET_URL = 'https://example.invalid/data.tar.gz'
DATASET_VERSION = 'v1.0'

def build_dataset(root='data/imagenet'):
    """Load the ImageNet validation split."""
    return ImageFolder(root)

def build_transform():
    """Preprocessing pipeline for the images."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
