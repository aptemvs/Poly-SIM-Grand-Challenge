import torch
import random
from tqdm import tqdm
from utils.losses import OrthogonalProjectionLoss
from models.sbnet import SBNet


class Trainer:
    def __init__(self, model, config):
        self.model = model.to(config.device)
        self.config = config

        self.ce = torch.nn.CrossEntropyLoss()
        self.opl = OrthogonalProjectionLoss()
        self.opt = torch.optim.Adam(model.parameters(), lr=config.lr)

    def _get_modality_for_batch(self, batch_idx, num_batches, epoch):
        schedule = self.config.schedule.lower()
        if schedule == "random":
            return random.choice(["face", "voice"])
        elif schedule == "hefhev":
            return "face" if batch_idx < num_batches / 2 else "voice"
        elif schedule == "hevhef":
            return "voice" if batch_idx < num_batches / 2 else "face"
        elif schedule == "vfvf":
            return "voice" if epoch % 2 == 0 else "face"
        elif schedule == "fvfv":
            return "face" if epoch % 2 == 0 else "voice"
        else:
            return "face"  # Default fallback

    def train_epoch(self, loader, alpha, logger=None, epoch=0):
        self.model.train()
        total_loss = 0.0
        num_batches = len(loader)

        # tqdm only if debug or explicitly enabled
        pbar = tqdm(
            loader,
            desc=f"Epoch {epoch}",
            disable=not self.config.debug,
            leave=False,
        )

        is_sbnet = isinstance(self.model, SBNet)

        for batch_idx, (audio, face, labels) in enumerate(pbar):
            audio = audio.to(self.config.device, non_blocking=True)
            face = face.to(self.config.device, non_blocking=True)
            labels = labels.to(self.config.device, non_blocking=True)

            # --------------------------------------------------
            # TRAIN-TIME missing modality (batch-level)
            # --------------------------------------------------
            if (
                self.config.train_missing_modality is not None
                and self.config.missing_ratio > 0
            ):
                B = labels.size(0)
                k = int(self.config.missing_ratio * B)

                if k > 0:
                    idx = torch.randperm(B, device=labels.device)[:k]

                    if self.config.train_missing_modality == "audio":
                        audio[idx] = 0
                    elif self.config.train_missing_modality == "face":
                        face[idx] = 0

            if is_sbnet:
                current_modality = self._get_modality_for_batch(
                    batch_idx, num_batches, epoch
                )
                fused, logits, _, _ = self.model(
                    face=face, voice=audio, modality=current_modality
                )
            else:
                # For FOP or other architectures
                fused, logits, _, _ = self.model(face=face, voice=audio)

            loss = self.ce(logits, labels) + alpha * self.opl(fused, labels)

            # loss = self.ce(logits, labels)

            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        return avg_loss
