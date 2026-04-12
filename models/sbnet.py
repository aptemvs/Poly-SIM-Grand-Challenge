import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import fc_block, resize_to_dim


class SharedEmbedBranch(nn.Module):
    """
    Single shared branch for SBNet.
    Uses two FC layers and L2 normalization.
    """

    def __init__(self, input_dim=512, emb_dim=128, dropout=0.5):
        super().__init__()
        self.fc1 = fc_block(input_dim, emb_dim, dropout)
        self.fc2 = fc_block(emb_dim, emb_dim, dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.fc2(x)
        x = F.normalize(x, p=2, dim=1)
        return x


class SBNet(nn.Module):
    """
    Single-branch SBNet.

    Important:
    - SBNet uses ONE shared branch for both modalities.
    - Face and voice are aligned to the same input dimension first.
    - Forward pass strictly expects ONE modality to be processed through the shared branch.
    """

    def __init__(self, config, face_dim, voice_dim):
        super().__init__()
        self.config = config
        self.face_dim = face_dim
        self.voice_dim = voice_dim
        self.input_dim = max(face_dim, voice_dim)

        self.embed_branch = SharedEmbedBranch(
            input_dim=self.input_dim, emb_dim=config.embedding_dim
        )

        self.classifier = nn.Linear(config.embedding_dim, config.resolved_num_classes)

    def encode(self, feats):
        feats = resize_to_dim(feats, self.input_dim)
        return self.embed_branch(feats)

    def forward(self, face=None, voice=None, modality=None):
        if modality not in {"face", "voice"}:
            raise ValueError("SBNet requires modality='face' or modality='voice'")

        if modality == "face":
            if face is None:
                raise ValueError("face tensor is required when modality='face'")
            fused = self.encode(face)
            face_e = fused
            voice_e = None
        else:
            if voice is None:
                raise ValueError("voice tensor is required when modality='voice'")
            fused = self.encode(voice)
            face_e = None
            voice_e = fused

        logits = self.classifier(fused)
        return fused, logits, face_e, voice_e
