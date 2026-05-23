import copy
import torch
import torch.nn as nn
import sys

sys.path.insert(0, '/content/drive/MyDrive/Self-Supervised-Learning')

from models.resnet import ResNetEncoder
from models.projection_head import ProjectionHead
from models.predictor import Predictor


class BYOL(nn.Module):
    """
    Bootstrap Your Own Latent.

    Two networks:

    Online network  : encoder -> projector -> predictor
                      updated by gradient descent
    Target network  : encoder -> projector (no predictor)
                      updated by EMA of online network weights

    The asymmetry (predictor on online side only) combined with
    the EMA target prevents representational collapse without
    needing any negative pairs.

    Args:
        encoder_dim    : encoder output size (512)
        projection_dim : projection head output size (128)
        momentum       : EMA momentum (0.996, increases toward 1.0)
    """

    def __init__(self, encoder_dim=512, projection_dim=128, momentum=0.996):
        super(BYOL, self).__init__()

        self.momentum = momentum

        # ── online network ────────────────────────────────
        self.online_encoder   = ResNetEncoder(out_dim=encoder_dim)
        self.online_projector = ProjectionHead(
            in_dim=encoder_dim,
            hidden_dim=encoder_dim,
            out_dim=projection_dim
        )
        self.predictor = Predictor(
            in_dim=projection_dim,
            hidden_dim=encoder_dim,
            out_dim=projection_dim
        )

        # ── target network ────────────────────────────────
        # exact copy of online encoder and projector
        # no predictor — this is what breaks the symmetry
        self.target_encoder   = copy.deepcopy(self.online_encoder)
        self.target_projector = copy.deepcopy(self.online_projector)

        # target never receives gradients
        for param in self.target_encoder.parameters():
            param.requires_grad = False
        for param in self.target_projector.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def update_target(self):
        """
        EMA update — called after every gradient step.

        θ_target ← m * θ_target + (1 - m) * θ_online

        The target slowly tracks the online network.
        Never touches the optimizer or loss.
        """
        for op, tp in zip(
            self.online_encoder.parameters(),
            self.target_encoder.parameters()
        ):
            tp.data = self.momentum * tp.data + (1 - self.momentum) * op.data

        for op, tp in zip(
            self.online_projector.parameters(),
            self.target_projector.parameters()
        ):
            tp.data = self.momentum * tp.data + (1 - self.momentum) * op.data

    def online_forward(self, x):
        """
        Full online pass.
        encoder -> projector -> predictor -> q
        """
        y = self.online_encoder(x)
        z = self.online_projector(y)
        q = self.predictor(z)
        return q

    @torch.no_grad()
    def target_forward(self, x):
        """
        Target pass — no gradients flow through here.
        encoder -> projector -> z
        No predictor.
        """
        y = self.target_encoder(x)
        z = self.target_projector(y)
        return z

    def forward(self, x1, x2):
        """
        Symmetric forward pass.

        Direction 1: online(x1) predicts target(x2)
        Direction 2: online(x2) predicts target(x1)

        Both directions computed and losses averaged.
        Gradients only flow through the online path.

        Returns:
            q1, q2 : online predictions
            z1, z2 : target projections (no gradient)
        """
        q1 = self.online_forward(x1)
        q2 = self.online_forward(x2)

        z1 = self.target_forward(x1)
        z2 = self.target_forward(x2)

        return q1, q2, z1, z2

    def get_representation(self, x):
        """
        Used after training for downstream tasks.
        Returns online encoder output only.
        Projection head and predictor are discarded.
        """
        return self.online_encoder(x)
