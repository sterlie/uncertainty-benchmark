import torch
import torch.nn.functional as F


def bernoulli_entropy(p, eps=1e-6):
    p = p.clamp(eps, 1 - eps)
    entropy = -(p * torch.log(p) + (1 - p) * torch.log(1 - p))
    return entropy



def multi_label_uncertainty(predictions, reduction=True, sigmoid=True, eps=1e-6):
    # Predictive entropy
    p_t = torch.sigmoid(predictions) if sigmoid else predictions
    mean_p = p_t.mean(dim=0)
    total_uncertainty = bernoulli_entropy(mean_p, eps)

    # Aleatoric entropy
    aleatoric_uncertainty = bernoulli_entropy(p_t, eps).mean(dim=0)

    # Epistemic uncertainty (mutual information)
    epistemic_uncertainty = total_uncertainty - aleatoric_uncertainty

    if reduction:
        total_uncertainty = total_uncertainty.mean(dim=1)
        aleatoric_uncertainty = aleatoric_uncertainty.mean(dim=1)
        epistemic_uncertainty = epistemic_uncertainty.mean(dim=1)
    return total_uncertainty, aleatoric_uncertainty, epistemic_uncertainty


def multi_class_uncertainty(predictions, mean_prediction, eps=1e-8):
    # Total uncertainty (entropy of mean prediction)
    total_uncertainty = -torch.sum(mean_prediction * torch.log(mean_prediction + eps), dim=1)

    # Aleatoric uncertainty (expected entropy)
    entropies = -torch.sum(predictions * torch.log(predictions + eps), dim=2)
    aleatoric_uncertainty = entropies.mean(dim=0)

    # Epistemic uncertainty (mutual information)
    epistemic_uncertainty = total_uncertainty - aleatoric_uncertainty

    return total_uncertainty, aleatoric_uncertainty, epistemic_uncertainty
