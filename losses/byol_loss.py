import torch 
import torch.nn.functional as F
def byol_loss(q,z):
  """
      Normalized MSE between online prediction and target projection.

    Both vectors are L2-normalized first, then MSE is computed.
    This is mathematically equivalent to:

        2 - 2 * cosine_similarity(q, z)

    Which means:
    - Loss = 0 when q and z point in the same direction
    - Loss = 2 when q and z point in opposite directions
    - Loss = 4 when summed over both directions (symmetric)

    No temperature. No negatives. No softmax.
    Just: make your prediction match the target.

    Args:
        q : online prediction, shape (N, dim)
        z : target projection, shape (N, dim)  [stop gradient applied outside]
    """
  q=F.normalize(q,dim=-1)
  z=F.normalize(z,dim=-1)
  return 2-2*(q*z).sum(dim=-1).mean()
