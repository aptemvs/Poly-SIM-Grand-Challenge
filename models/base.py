import torch
import torch.nn as nn
import torch.nn.functional as F


def resize_to_dim(x, target_dim=512):
    """
    Pads or truncates input tensor to target_dim.
    x: (B, D)
    """
    if x is None:
        return None

    current_dim = x.size(1)

    if current_dim < target_dim:
        pad_size = target_dim - current_dim
        pad = torch.zeros(x.size(0), pad_size, device=x.device, dtype=x.dtype)
        x = torch.cat([x, pad], dim=1)
    elif current_dim > target_dim:
        x = x[:, :target_dim]

    return x


def fc_block(in_dim, out_dim, dropout=0.5):
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.BatchNorm1d(out_dim),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
    )


class EmbedBranch(nn.Module):
    """
    Simple embedding branch for FOP.
    """

    def __init__(self, feat_dim, emb_dim, dropout=0.5):
        super().__init__()
        self.fc = fc_block(feat_dim, emb_dim, dropout)

    def forward(self, x):
        x = self.fc(x)
        return F.normalize(x, p=2, dim=1)
