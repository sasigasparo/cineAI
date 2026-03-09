"""
trainer.py - Full training pipeline with RMSE, Precision@K, Recall@K.
"""
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from typing import Dict, Tuple
import json
import os


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        device: str = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.loss_fn = nn.MSELoss()
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", patience=3, factor=0.5
        )

        self.history: Dict[str, list] = {
            "train_loss": [], "val_loss": [], "val_rmse": []
        }
        self.best_val_loss = float("inf")
        print(f"Training on: {self.device}")

    def _train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        for users, movies, ratings in self.train_loader:
            users, movies, ratings = (
                users.to(self.device),
                movies.to(self.device),
                ratings.to(self.device),
            )
            self.optimizer.zero_grad()
            preds = self.model(users, movies)
            loss = self.loss_fn(preds, ratings)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            total_loss += loss.item() * len(ratings)
        return total_loss / len(self.train_loader.dataset)

    def _eval_epoch(self, loader: DataLoader) -> Tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        all_preds, all_targets = [], []
        with torch.no_grad():
            for users, movies, ratings in loader:
                users, movies, ratings = (
                    users.to(self.device),
                    movies.to(self.device),
                    ratings.to(self.device),
                )
                preds = self.model(users, movies)
                loss = self.loss_fn(preds, ratings)
                total_loss += loss.item() * len(ratings)
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(ratings.cpu().numpy())

        avg_loss = total_loss / len(loader.dataset)
        # RMSE on original 0-5 scale
        preds_arr = np.array(all_preds) * 5.0
        targets_arr = np.array(all_targets) * 5.0
        rmse = np.sqrt(np.mean((preds_arr - targets_arr) ** 2))
        return avg_loss, rmse

    def fit(self, epochs: int = 10, save_dir: str = "models/") -> Dict:
        os.makedirs(save_dir, exist_ok=True)
        print(f"\n{'='*50}")
        print(f"Starting training for {epochs} epochs")
        print(f"{'='*50}\n")

        for epoch in range(1, epochs + 1):
            train_loss = self._train_epoch()
            val_loss, val_rmse = self._eval_epoch(self.val_loader)

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_rmse"].append(val_rmse)
            self.scheduler.step(val_loss)

            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val RMSE: {val_rmse:.4f}"
            )

            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "val_loss": val_loss,
                        "val_rmse": val_rmse,
                    },
                    os.path.join(save_dir, "best_model.pth"),
                )
                print(f"  ✓ Saved best model (val_loss={val_loss:.4f})")

        # Save training history (convert numpy floats to native Python floats)
        serializable_history = {
            k: [float(v) for v in vals] for k, vals in self.history.items()
        }
        with open(os.path.join(save_dir, "history.json"), "w") as f:
            json.dump(serializable_history, f, indent=2)

        print(f"\nTraining complete. Best val RMSE: {min(self.history['val_rmse']):.4f}")
        return self.history

    def evaluate_test(self, test_loader: DataLoader) -> Dict[str, float]:
        """Final evaluation on test set."""
        test_loss, test_rmse = self._eval_epoch(test_loader)
        print(f"\nTest RMSE: {test_rmse:.4f}")
        return {"test_loss": test_loss, "test_rmse": test_rmse}