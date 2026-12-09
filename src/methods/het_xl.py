import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from omegaconf import OmegaConf

from src.methods.method import Method
from src.methods.method_factory import register_method
from src.models.model_factory import ModelFactory


def get_last_linear_layer(model):
    last_linear = None
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            last_linear = module
            last_name = name
    return last_name, last_linear

@register_method("het_xl")
class HetXL(Method):
    def _get_checkpoint_state(self):
        return {
            "model": self.model.state_dict(),
            "low_rank_cov_layer": self._low_rank_cov_layer.state_dict(),
            "diagonal_std_layer": self._diagonal_std_layer.state_dict(),
        }

    def _load_checkpoint_state(self, checkpoint):
        if "model" in checkpoint:
            self.model.load_state_dict(checkpoint["model"])
            self._low_rank_cov_layer.load_state_dict(checkpoint["low_rank_cov_layer"])
            self._diagonal_std_layer.load_state_dict(checkpoint["diagonal_std_layer"])
            return

        # Backward compatibility with older base-model-only checkpoints.
        self.model.load_state_dict(checkpoint)

    def hook(self, module, input, output):
        self.features = output

    def __init__(self, config):
        self.sample_size = config.method.get('sample_size', 100)
        self.matrix_rank = config.method.get('matrix_rank', 16)
        self.temperature = config.method.get('temperature', 1.0)
        self.use_het = config.method.get('use_het', False)
        self.num_classes = config.dataset.get('num_classes', 10)
        # use_het=True  → samples in logit space (num_classes dims)
        # use_het=False → samples in feature space (hidden_dim dims); output_features
        #                 config value is ignored to avoid shape mismatches.
        if self.use_het:
            self.output_features = self.num_classes
            self.feature_dim = config.model.get('hidden_dim', config.method.get('output_features', 512))
        else:
            self.feature_dim = config.model.get('hidden_dim', config.method.get('output_features', 512))
            self.output_features = self.feature_dim
        super(HetXL, self).__init__(config)
        self.ood_threshold = config.method.get('ood_threshold', 0.0)
        self.misclassify_threshold = config.method.get('misclassify_threshold', self.ood_threshold)
        self.model_dir = "het_xl"

        self.named_modules = dict(self.model.named_modules())
        self.key = list(self.named_modules.keys())[-2]
        self.features = None

    def init_model(self):
        """Initialize the model. Must be implemented by child classes."""
        self.model = ModelFactory.create(self.config)
        self._low_rank_cov_layer = nn.Linear(
            in_features=self.feature_dim,
            out_features=self.output_features * self.matrix_rank,
        )
        self._diagonal_std_layer = nn.Linear(
            in_features=self.feature_dim,
            out_features=self.output_features,
        )
        self._min_scale_monte_carlo = 1e-3
        self.model.to(self.device)
        self._low_rank_cov_layer.to(self.device)
        self._diagonal_std_layer.to(self.device)

    def init_optimizer(self):
        """Initialize the optimizer. Must be implemented by child classes."""
        optimizer_name = str(self.config.optimizer.name).lower()
        if optimizer_name.startswith("sgd"):
            optimizer_class = torch.optim.SGD
        elif optimizer_name.startswith("adam"):
            optimizer_class = torch.optim.Adam
        else:
            raise ValueError(f"Unknown optimizer: {self.config.optimizer.name}")
        arguments = OmegaConf.to_container(self.config.optimizer)
        arguments.pop("name")
        arguments.pop("epochs")
        scheduler_arguments = arguments.pop("scheduler", None)
        arguments.pop("early_stopping_patience", None)
        arguments.pop("early_stopping_min_delta", None)
        arguments.pop("early_stopping_monitor", None)
        self.optimizer = optimizer_class(
            [{"params": self.model.parameters()}, {"params": self._low_rank_cov_layer.parameters()}, {"params": self._diagonal_std_layer.parameters()}],
            **arguments,
        )
        self.scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer, scheduler_arguments["milestones"], scheduler_arguments["gamma"]) if scheduler_arguments is not None else None

    def build_base_model(self, retrain=False, **kwargs):
        pass

    def save_model(self, path: str) -> None:
        torch.save(self._get_checkpoint_state(), path)

    def load_model(self, path: str, train_loader=None, val_loader=None) -> None:
        checkpoint = torch.load(path, weights_only=True, map_location=self.device)
        has_full_state = isinstance(checkpoint, dict) and all(
            k in checkpoint for k in ("model", "low_rank_cov_layer", "diagonal_std_layer")
        )

        if has_full_state:
            self._load_checkpoint_state(checkpoint)
            return

        # Legacy compatibility: base-model-only checkpoints need HetXL heads to be refit.
        self._load_checkpoint_state(checkpoint)
        if train_loader is not None and val_loader is not None:
            print("Loaded legacy HetXL checkpoint without uncertainty heads. Refitting HetXL layers...")
            self.train_uncertainty_method(train_loader, val_loader)
            self.save_model(path)
        else:
            print("Warning: loaded legacy HetXL base-model-only checkpoint without refitting uncertainty layers.")

    def run_model(self, inputs: torch.Tensor, return_mean=True, return_variance=False):
        self.handle = self.named_modules[self.key].register_forward_hook(self.hook)

        outputs = self.model(inputs)
        features = self.model.features if hasattr(self.model, "features") else self.features
        B = features.shape[0]
        D_out = self.output_features
        R = self.matrix_rank
        S = self.sample_size

        low_rank_cov = self._low_rank_cov_layer(features).reshape(-1, D_out, R)  # [B, C | D, R]
        diagonal_std = (F.softplus(self._diagonal_std_layer(features)) + self._min_scale_monte_carlo)  # [B, C | D]

        diagonal_samples = diagonal_std.unsqueeze(1) * torch.randn(B, S, D_out, device=features.device)  # [B, S, C | D]
        standard_samples = torch.randn(B, S, R, device=features.device)  # [B, S, R]
        einsum_res = torch.einsum("bdr, bsr -> bsd", low_rank_cov, standard_samples)  # [B, S, C | D]
        samples = einsum_res + diagonal_samples  # [B, S, C | D]

        name, last_layer = get_last_linear_layer(self.model)

        if self.use_het:
            logits = last_layer(features)  # [B, C]
            logits = logits.unsqueeze(1) + samples  # [B, S, C]
        else:
            pre_logits = features.unsqueeze(1) + samples  # [B, S, D]
            logits = last_layer(pre_logits)

        # Estimated variance of each class logit under the noise covariance Sigma = V V^T + diag(sigma^2)
        if self.use_het:
            # noise on the logits: Var(logit_c) = sigma_c^2 + sum_r V_cr^2
            variance = diagonal_std ** 2 + (low_rank_cov ** 2).sum(dim=-1)  # [B, C]
        else:
            # noise on the features, passed through the last layer W: Var(logits) = diag(W Sigma W^T)
            W = last_layer.weight  # [C, D]
            WV = torch.einsum("cd, bdr -> bcr", W, low_rank_cov)  # [B, C, R]
            variance = (WV ** 2).sum(-1) + (diagonal_std ** 2) @ (W ** 2).T  # [B, C]

        variance = variance / self.temperature ** 2
        logits_temperature = logits / self.temperature
        self.handle.remove()

        mean_logits = logits_temperature.mean(dim=1)
        if self.is_multilabel:
            p = torch.sigmoid(mean_logits)
            variance = (p * (1 - p)).square() * variance
        else:
            p = torch.softmax(mean_logits, dim=-1)
            variance = p.square() * ((1 - 2 * p) * variance + (p.square() * variance).sum(-1, keepdim=True))

        if return_mean:
            if return_variance:
                return logits_temperature.mean(dim=1), variance
            return logits_temperature.mean(dim=1)
        if return_variance:
            return logits_temperature.transpose(0, 1), variance
        return logits_temperature.transpose(0, 1)


    def train_uncertainty_method(self, train_loader, valid_loader, loss_weight=None):
        optimizer = self.optimizer
        if self.is_multilabel:
            criterion = nn.BCEWithLogitsLoss(pos_weight=loss_weight)
        else:
            criterion = nn.CrossEntropyLoss(loss_weight)

        # Training
        best_val_loss = float('inf')
        epochs = self.config.optimizer.get('epochs', 10)
        dataset_name = self.config.dataset.name
        model_name = self.config.model.name
        _best_ckpt = Path(str(self.config.output.root)) / "models" / dataset_name / "het_xl" / f"best_model_{model_name}.pt"
        _best_ckpt.parent.mkdir(parents=True, exist_ok=True)
        print("Any trainable params:",
              any(p.requires_grad for p in self.model.parameters()))
        for epoch in range(epochs):
            self.model.train()
            total_loss = 0.0
            total_correct = 0

            for batch_idx, (inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                if self.is_multilabel:
                    targets = targets.float()
                else:
                    targets = targets.squeeze(1).long() if targets.ndim == 2 else targets.long()

                optimizer.zero_grad()
                outputs = self.run_model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                if self.is_multilabel:
                    total_correct += ((outputs > 0) == targets).sum().item()
                else:
                    total_correct += (outputs.argmax(1) == targets).sum().item()

            avg_loss = total_loss / len(train_loader)

            # Validation
            self.model.eval()
            val_loss = 0.0
            val_correct = 0

            with torch.no_grad():
                for inputs, targets in valid_loader:
                    inputs = inputs.to(self.device)
                    targets = targets.to(self.device)
                    if self.is_multilabel:
                        targets = targets.float()
                    else:
                        targets = targets.squeeze(1).long() if targets.ndim == 2 else targets.long()

                    outputs = self.run_model(inputs)
                    # print(outputs, targets)
                    loss = criterion(outputs, targets)

                    val_loss += loss.item()
                    if self.is_multilabel:
                        val_correct += ((outputs > 0) == targets).sum().item()
                    else:
                        val_correct += (outputs.argmax(1) == targets).sum().item()

            avg_val_loss = val_loss / len(valid_loader)
            if self.is_multilabel:
                val_acc = val_correct / valid_loader.dataset[0][1].numel() / len(valid_loader.dataset)
            else:
                val_acc = val_correct / len(valid_loader.dataset)

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(self._get_checkpoint_state(), _best_ckpt)

            print(
                f'Epoch {epoch + 1}/{epochs} - Train: Loss: {avg_loss:.4f}, Accuracy: {(total_correct / train_loader.dataset[0][1].numel() / len(train_loader.dataset)) if self.is_multilabel else (total_correct / len(train_loader.dataset)):.4f}\nValidation: Loss {avg_val_loss:.4f}, Accuracy: {val_acc:.4f}')

        if _best_ckpt.exists():
            checkpoint = torch.load(_best_ckpt, map_location=self.device, weights_only=True)
            self._load_checkpoint_state(checkpoint)
            _best_ckpt.unlink()

        return self.model

    def train_model(self, train_loader, val_loader, **kwargs):
        self.train_uncertainty_method(train_loader, val_loader)

    def inference(self, loader: torch.utils.data.DataLoader):
        self.model.eval()

        predictions = []
        labels = []
        variances = []
        with torch.no_grad():
            for inputs, targets in loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                preds, variance = self.run_model(inputs, return_mean=False, return_variance=True)
                preds = preds if self.is_multilabel else F.softmax(preds, dim=2)
                predictions.append(preds.cpu())
                variances.append(variance.cpu())
                labels.append(targets)

        predictions = torch.cat(predictions, dim=1)
        labels = torch.cat(labels, dim=0)
        variances = torch.cat(variances, dim=0)  # [N, C] logit variance per class
        return predictions, labels, variances

    def measure_uncertainty(self, loader: torch.utils.data.DataLoader):
        predictions, ground_truth, variance = self.inference(loader)
        predictions = predictions.to(self.device)
        ground_truth = ground_truth.to(self.device)
        mean_prediction = predictions.mean(dim=0)

        if self.is_multilabel:
            reduction = not bool(self.config.method.get('uncertainty_per_class', self.config.dataset.get('uncertainty_per_class', False)))
            mean_prediction = torch.sigmoid(mean_prediction)
        else:
            reduction = True

        # Aleatoric uncertainty = the variance estimated by HET-XL.
        aleatoric_uncertainty = variance.to(self.device)  # [N, C]
        if reduction:
            aleatoric_uncertainty = aleatoric_uncertainty.sum(-1)  # [N]
        total_uncertainty = aleatoric_uncertainty
        epistemic_uncertainty = torch.zeros_like(aleatoric_uncertainty)

        return {
            "predictions": mean_prediction,
            "predicted_labels": (mean_prediction > 0.5).long() if self.is_multilabel else mean_prediction.argmax(dim=-1),
            "ground_truth": ground_truth,
            "total_uncertainty": total_uncertainty,
            "aleatoric_uncertainty": aleatoric_uncertainty,
            "epistemic_uncertainty": epistemic_uncertainty,
            "out_of_distribution": total_uncertainty,
            "misclassification": total_uncertainty,
            "ambiguous": aleatoric_uncertainty,
        }
