import torch 
import torch.nn as nn 
import sys 

sys.path.insert(0,'/content/drive/MyDrive/Self-Supervised-Learning')

from models.resnet import ResNetEncoder
from models.projection_head import ProjectionHead 

"""
    Full SimCLR model.

    Connects three components:
    1. Encoder        : ResNet-18 -> produces representation y (512-dim)
    2. Projection head: MLP -> produces projection z (128-dim)
    3. Loss           : NT-Xent (defined separately, called during training)

    During training  : both encoder and projection head are updated
    After training   : projection head is discarded, only encoder is kept

    Args:
        encoder_dim    : output dim of the encoder (default 512)
        projection_dim : output dim of the projection head (default 128)
    """

class SimCLR(nn.Module):
    def __init__(self,encoder_dim=512,projection_dim=128):
        super(SimCLR,self).__init__()
        self.encoder= ResNetEncoder(out_dim=encoder_dim) 
        self.projector=ProjectionHead(
            in_dim=encoder_dim,
            hidden_dim=encoder_dim,
            out_dim=projection_dim
        
        )
    def forward(self,x1,x2):  
        """
        Takes two augmented views of the same batch.

        Args:
            x1 : view 1, shape (N, 3, 32, 32)
            x2 : view 2, shape (N, 3, 32, 32)

        Returns:
            z1 : projections from view 1, shape (N, 128)
            z2 : projections from view 2, shape (N, 128)
        """
        h1=self.encoder(x1)
        h2=self.encoder(x2)

        z1=self.projector(h1)
        z2=self.projector(h2)

        return z1,z2
    def get_representation(self,X):
        """
        Used after training for downstream tasks.
        Returns the encoder output only — projection head is bypassed.

        Args:
            x : input image batch, shape (N, 3, 32, 32)

        Returns:
            y : representation, shape (N, 512)
        """
        return self.encoder(X)


