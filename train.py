"""
train.py - Entry point for training the recommender model.
Run: python train.py
"""
import os
import sys
import json
import pickle

# Allow running from project root
sys.path.insert(0, os.path.dirname(__file__))

from recommender.dataset import DataProcessor
from recommender.model import RecommenderModel
from recommender.trainer import Trainer

DATA_DIR = "data/"
MODEL_DIR = "models/"
EMBEDDING_DIM = 32
EPOCHS = 20
LR = 1e-3


def main():
    # 1. Load and preprocess data
    processor = DataProcessor(data_dir=DATA_DIR, min_user_ratings=5)
    processor.load().preprocess()

    # 2. Split into DataLoaders
    train_loader, val_loader, test_loader = processor.split(
        test_size=0.15, val_size=0.10
    )

    # 3. Build model
    model = RecommenderModel(
        num_users=processor.num_users,
        num_movies=processor.num_movies,
        embedding_dim=EMBEDDING_DIM,
        hidden_dims=[256, 128, 64],
        dropout=0.3,
    )
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 4. Train
    trainer = Trainer(model, train_loader, val_loader, lr=LR)
    history = trainer.fit(epochs=EPOCHS, save_dir=MODEL_DIR)

    # 5. Test evaluation
    trainer.evaluate_test(test_loader)

    # 6. Save processor (user/movie maps) alongside the model
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(MODEL_DIR, "processor.pkl"), "wb") as f:
        pickle.dump(processor, f)
    print(f"\nProcessor saved to {MODEL_DIR}processor.pkl")

    # Save config
    config = {
        "num_users": processor.num_users,
        "num_movies": processor.num_movies,
        "embedding_dim": EMBEDDING_DIM,
        "hidden_dims": [256, 128, 64],
    }
    with open(os.path.join(MODEL_DIR, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(f"Config saved to {MODEL_DIR}config.json")


if __name__ == "__main__":
    main()
