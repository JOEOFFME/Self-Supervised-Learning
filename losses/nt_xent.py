import torch
import torch.nn as nn
import torch.nn.functional as F


class NTXentLoss(nn.Module):
    """
    Normalized Temperature-scaled Cross Entropy Loss (NT-Xent)
    Used in SimCLR.

    For a batch of N images we have 2N views total.
    For each anchor, the loss asks: can I find my positive partner
    among the other 2N-1 vectors?

    Args:
        temperature : scaling factor tau (default 0.5)
        device      : cuda or cpu
    """

    def __init__(self, temperature=0.5, device='cuda'):
        super(NTXentLoss, self).__init__()
        self.temperature = temperature
        self.device = device

    def forward(self, z1, z2):
        """
        Args:
            z1 : projections from view 1, shape (N, dim)
            z2 : projections from view 2, shape (N, dim)

        Returns:
            scalar loss value
        """
        N = z1.shape[0]

      
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

     
        # shape: (2N, dim)
        z = torch.cat([z1, z2], dim=0)

        # step 3: compute full (2N x 2N) cosine similarity matrix
        sim_matrix = torch.matmul(z, z.T) / self.temperature

        
        mask = torch.eye(2 * N, dtype=torch.bool).to(self.device)
        sim_matrix = sim_matrix.masked_fill(mask, float('-inf'))

        # anchor i -> positive at i+N
        # anchor i+N -> positive at i
        labels = torch.cat([
            torch.arange(N, 2 * N),
            torch.arange(0, N)
        ]).to(self.device)


        loss = F.cross_entropy(sim_matrix, labels)

        return loss
