"""PyTorch models for two-stage GRU autoencoder and MLP classification.

Install PyTorch to use this module. Train the autoencoder with a reconstruction
objective, then pass it to the classifier, which takes a frozen encoder snapshot.
Inputs are prepared tensors. This module does not fit preprocessing or losses.
"""

from copy import deepcopy

import torch
from torch import Tensor, nn


class GRUAutoencoder(nn.Module):
    """Reconstruct sequences through a 16-dimensional bottleneck by default.

    Inputs have shape (batch, 3 * channels, time): observed-only values,
    observation flags, and elapsed times, in that order. Reconstruction has
    shape (batch, channels, time). Apply denoising and mask the loss externally.
    """

    def __init__(self, channels: int, latent_dim: int = 16) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.GRU(3 * channels, 32, batch_first=True)
        self.bottleneck = nn.Linear(32, latent_dim)
        self.decoder = nn.GRU(latent_dim + 1, 32, batch_first=True)
        self.output = nn.Linear(32, channels)

    def encode(self, sequence: Tensor) -> Tensor:
        _, hidden = self.encoder(sequence.transpose(1, 2))
        return self.bottleneck(hidden[-1])

    def forward(self, sequence: Tensor) -> Tensor:
        latent = self.encode(sequence)
        steps = sequence.shape[-1]
        positions = torch.linspace(0, 1, steps, device=latent.device, dtype=latent.dtype)
        positions = positions.view(1, steps, 1).expand(latent.shape[0], -1, -1)
        decoder_inputs = torch.cat((latent.unsqueeze(1).expand(-1, steps, -1), positions), dim=-1)
        decoded, _ = self.decoder(decoder_inputs)
        return self.output(decoded).transpose(1, 2)


class AEMLP(nn.Module):
    """Predict binary logits from a frozen encoder and auxiliary features.

    Pass latent means and scales fitted on training patients, or omit both
    to leave latents unscaled. Auxiliary input has shape (batch, aux_dim).
    Apply sigmoid to the returned logits to obtain predicted probabilities.
    """

    def __init__(
        self,
        autoencoder: GRUAutoencoder,
        aux_dim: int,
        *,
        latent_mean: Tensor | None = None,
        latent_scale: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.encoder = deepcopy(autoencoder.encoder).requires_grad_(False)
        self.bottleneck = deepcopy(autoencoder.bottleneck).requires_grad_(False)
        latent_dim = autoencoder.latent_dim
        reference = self.bottleneck.weight

        if (latent_mean is None) != (latent_scale is None):
            raise ValueError("Provide both latent_mean and latent_scale, or neither")
        if latent_mean is None:
            mean = reference.new_zeros(latent_dim)
            scale = reference.new_ones(latent_dim)
        else:
            mean = torch.as_tensor(latent_mean).to(reference).detach().clone()
            scale = torch.as_tensor(latent_scale).to(reference).detach().clone()
            if mean.shape != (latent_dim,) or scale.shape != (latent_dim,):
                raise ValueError(f"Expected latent statistics of shape ({latent_dim},)")
            if not (torch.isfinite(mean).all() and torch.isfinite(scale).all() and (scale > 0).all()):
                raise ValueError("Latent statistics must be finite and scales must be positive")

        self.register_buffer("latent_mean", mean)
        self.register_buffer("latent_scale", scale)
        self.head = nn.Sequential(
            nn.Linear(aux_dim + latent_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        ).to(reference)

    def forward(self, sequence: Tensor, auxiliary: Tensor) -> Tensor:
        with torch.no_grad():
            _, hidden = self.encoder(sequence.transpose(1, 2))
            latent = (self.bottleneck(hidden[-1]) - self.latent_mean) / self.latent_scale
        features = torch.cat((auxiliary, latent), dim=1)
        return self.head(features).squeeze(1)
