import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import EmbedBranch


class LinearFusion(nn.Module):
    """
    Weighted linear fusion for FOP.
    """

    def __init__(self):
        super().__init__()
        self.w1 = nn.Parameter(torch.rand(1))
        self.w2 = nn.Parameter(torch.rand(1))

    def forward(self, face, voice):
        return self.w1 * face + self.w2 * voice


class GatedFusion(nn.Module):
    """
    Optional gated fusion for FOP.
    """

    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())

    def forward(self, face, voice):
        gate = self.gate(torch.cat([face, voice], dim=1))
        return gate * face + (1.0 - gate) * voice


class FOP(nn.Module):
    """
    Two-branch FOP model.

    Returns:
        fused, logits, face_e, voice_e
    """

    def __init__(self, config, face_dim, voice_dim):
        super().__init__()
        self.config = config

        self.face_branch = EmbedBranch(face_dim, config.embedding_dim)
        self.voice_branch = EmbedBranch(voice_dim, config.embedding_dim)

        if getattr(config, "fusion", "linear") == "gated":
            self.fusion = GatedFusion(config.embedding_dim)
        else:
            self.fusion = LinearFusion()

        self.classifier = nn.Linear(config.embedding_dim, config.resolved_num_classes)

    def forward(self, face, voice, modality=None):
        # modality is ignored for FOP, but added for signature compatibility
        if face is None or voice is None:
            raise ValueError("FOP requires both face and voice tensors.")

        face_e = self.face_branch(face)
        voice_e = self.voice_branch(voice)

        fused = self.fusion(face_e, voice_e)
        fused = F.normalize(fused, p=2, dim=1)

        logits = self.classifier(fused)
        return fused, logits, face_e, voice_e
