"""BUSH objective used in the MARS and Duke E100 training scripts."""

import torch
from torch.nn import functional as F


def hard_triplet(embedding, labels, margin=0.3):
    distances = torch.cdist(embedding, embedding)
    same = labels[:, None] == labels[None, :]
    positive = same & ~torch.eye(len(labels), device=labels.device, dtype=torch.bool)
    hardest_positive = distances.masked_fill(~positive, -1).max(1).values
    closest_negative = distances.masked_fill(same, 10).min(1).values
    return F.relu(hardest_positive - closest_negative + margin).mean()


def relational_margins(similarities, labels):
    same = labels[:, None] == labels[None, :]
    positive = same & ~torch.eye(len(labels), device=labels.device, dtype=torch.bool)
    valid = positive[:, :, None] & ~same[:, None, :]
    return (similarities[:, :, None] - similarities[:, None, :])[valid]


def objective(clean, masked, teacher, labels, head):
    """Teacher rows are aligned, unit-normalized PSTA embeddings from the frozen cache."""
    clean_z = F.normalize(clean, dim=1)
    masked_z = F.normalize(masked, dim=1)
    clean_sim = clean_z @ clean_z.T
    masked_sim = masked_z @ masked_z.T
    teacher_sim = (teacher @ teacher.T).detach()

    def identity_loss(features, normalized):
        ce = F.cross_entropy(head(features), labels, label_smoothing=0.1)
        return ce + hard_triplet(normalized, labels)

    task = 0.7 * identity_loss(clean, clean_z) + 0.3 * identity_loss(masked, masked_z)
    clean_margin = relational_margins(clean_sim, labels).detach()
    masked_margin = relational_margins(masked_sim, labels)
    teacher_margin = relational_margins(teacher_sim, labels)
    weights = (teacher_margin > 0).float() * (
        1 + (clean_margin - masked_margin.detach()).clamp(0, 2)
    )
    target = torch.maximum(clean_margin.clamp_min(0), teacher_margin).clamp_max(2)
    penalty = (
        weights * F.relu(target - masked_margin).square()
    ).sum() / weights.sum().clamp_min(1)
    kd = (F.mse_loss(clean_sim, teacher_sim) + penalty) / 2
    return task + 2 * kd
