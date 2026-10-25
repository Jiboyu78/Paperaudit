"""Training entrypoint."""
import torch
from src.model import build_model
from src.data import build_transform

def main():
    """Train the model."""
    seed = 42
    torch.manual_seed(seed)
    transform = build_transform()
    model = build_model()
    train(model, transform)

def train(model, transform):
    batch_size = 32
    learning_rate = 0.0003
    weight_decay = 0.01
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    for batch in loader:
        loss = model(batch)
        loss.backward()
        optimizer.step()

if __name__ == '__main__':
    main()
