import torch
from torch.nn import functional as F


def dirichlet_kl(source, target):
    """KL(Dir(source) || Dir(target)) for each sample and view."""
    source_sum = source.sum(dim=-1, keepdim=True)
    target_sum = target.sum(dim=-1, keepdim=True)
    log_normalizer_ratio = (
        torch.lgamma(source_sum) - torch.lgamma(target_sum)
        + (torch.lgamma(target) - torch.lgamma(source)).sum(dim=-1, keepdim=True)
    )
    expectation = (source - target) * (
        torch.digamma(source) - torch.digamma(source_sum)
    )
    return log_normalizer_ratio.squeeze(-1) + expectation.sum(dim=-1)


def evidential_supervision(alpha, labels, kl_weight):
    target = F.one_hot(labels, num_classes=alpha.shape[-1]).to(dtype=alpha.dtype)
    strength = alpha.sum(dim=-1, keepdim=True)
    cross_entropy = (target * (torch.digamma(strength) - torch.digamma(alpha))).sum(dim=-1)
    adjusted = 1 + (alpha - 1) * (1 - target)
    regularization = dirichlet_kl(adjusted, torch.ones_like(adjusted))
    return cross_entropy + kl_weight * regularization


def distillation_losses(students, consistent, complementary, fused):
    """First-order class KL and second-order Dirichlet KL."""
    consistent = consistent.detach()
    complementary = complementary.detach()
    fused = fused.detach()
    log_student = students.log() - students.sum(dim=-1, keepdim=True).log()
    teacher = torch.stack((consistent, complementary))
    teacher_prob = teacher / teacher.sum(dim=-1, keepdim=True)
    first_order = F.kl_div(
        log_student.unsqueeze(0).expand(2, -1, -1, -1),
        teacher_prob.unsqueeze(1),
        reduction="none",
    ).sum(dim=-1).mean()
    second_order = dirichlet_kl(fused, students).mean()
    return first_order, second_order
