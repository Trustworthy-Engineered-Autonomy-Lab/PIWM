import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spatial_ae"))

from train_lander_spatial_ae import SpatialLanderAE


class AppearanceVectorQuantizer(nn.Module):
    def __init__(self, channels=16, num_embeddings=512, beta=0.25):
        super().__init__()
        self.codebook = nn.Embedding(num_embeddings, channels)
        nn.init.normal_(self.codebook.weight, mean=0.0, std=0.02)
        self.beta = beta
        self.register_buffer("initialized", torch.tensor(False))

    @torch.no_grad()
    def initialize_from_data(self, appearance):
        """Initialize codebook entries using real encoder features."""
        vectors = appearance.permute(0, 2, 3, 1).reshape(
            -1, appearance.shape[1]
        ).detach()

        count = self.codebook.num_embeddings

        if len(vectors) >= count:
            indices = torch.randperm(
                len(vectors), device=vectors.device
            )[:count]
        else:
            indices = torch.randint(
                len(vectors), (count,), device=vectors.device
            )

        self.codebook.weight.copy_(vectors[indices])
        self.initialized.fill_(True)

    def forward(self, appearance):
        b, c, h, w = appearance.shape

        vectors = appearance.permute(0, 2, 3, 1).reshape(-1, c)
        embeddings = self.codebook.weight

        distances = (
            vectors.square().sum(dim=1, keepdim=True)
            + embeddings.square().sum(dim=1)
            - 2 * vectors @ embeddings.T
        )

        indices = distances.argmin(dim=1)
        quantized = self.codebook(indices)

        codebook_loss = F.mse_loss(quantized, vectors.detach())
        commitment_loss = F.mse_loss(vectors, quantized.detach())
        vq_loss = codebook_loss + self.beta * commitment_loss

        quantized = vectors + (quantized - vectors).detach()

        quantized = quantized.reshape(b, h, w, c)
        quantized = quantized.permute(0, 3, 1, 2).contiguous()

        return quantized, vq_loss, indices.reshape(b, h, w)


class SpatialExtrinsicAE(nn.Module):
    def __init__(self, appearance_channels=16, num_embeddings=512):
        super().__init__()

        self.spatial = SpatialLanderAE(
            appearance_channels=appearance_channels
        )

        self.quantizer = AppearanceVectorQuantizer(
            channels=appearance_channels,
            num_embeddings=num_embeddings
        )

    def forward(self, images):
        state, appearance = self.spatial.encode(images)

        quantized, vq_loss, indices = self.quantizer(appearance)

        latent = torch.cat(
            [state, quantized.flatten(1)],
            dim=1
        )

        reconstruction = self.spatial.decode(latent)

        return {
            "reconstruction": reconstruction,
            "state": state,
            "appearance": appearance,
            "quantized": quantized,
            "vq_loss": vq_loss,
            "indices": indices,
        }


def smoke_test():
    torch.manual_seed(42)

    model = SpatialExtrinsicAE()
    model.train()

    images = torch.rand(2, 3, 96, 128)

    output = model(images)

    assert output["reconstruction"].shape == images.shape
    assert output["state"].shape == (2, 3)
    assert output["appearance"].shape == (2, 16, 6, 8)
    assert output["indices"].shape == (2, 6, 8)

    loss = (
        F.mse_loss(output["reconstruction"], images)
        + output["vq_loss"]
    )

    loss.backward()

    assert model.spatial.encoder[0].weight.grad is not None
    assert model.quantizer.codebook.weight.grad is not None

    print("PASS: Forward propagation")
    print("PASS: Tensor dimensions")
    print("PASS: Backpropagation")
    print("Total loss:", float(loss.detach()))


if __name__ == "__main__":
    smoke_test()
