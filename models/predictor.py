import torch 
import torch.nn as nn 

class Predictor(nn.Module):
  """
    Extra MLP sitting on top of the online projection head.
    This is the key asymmetry between online and target networks.
    The target network has no predictor — it stops at the projection.

    Same architecture as the projection head:
    Linear -> BN -> ReLU -> Linear

    Args:
        in_dim     : input size, same as projection output (128)
        hidden_dim : hidden layer size (512)
        out_dim    : output size (128)
    """
  def __init__(self,in_dim=128,hidden_dim=512,out_dim=128):
    super(Predictor,self).__init__()

    self.net=nn.Sequential(
        nn.Linear(in_dim,hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim,out_dim)
    )

    
    
  def forward(self,x):
    return self.net(x)
