import torch
import torch.nn as nn


class ProjectionHead(nn.Module):
    """
    MLP projection head used in both SimCLR and BYOL.

    Maps encoder output to a lower-dimensional space
    where the contrastive or regression loss is computed.

    Architecture: Linear -> BN -> ReLU -> Linear
    This gets discarded after training. Only the encoder is kept.

    Args:
        in_dim     : output size of the encoder (512 for ResNet-18)
        hidden_dim : size of the hidden layer (default 512)
        out_dim    : final projection size (default 128)
    """

    def __init__(self, in_dim=512, hidden_dim=512, out_dim=128):
        super(ProjectionHead, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        return self.net(x)
