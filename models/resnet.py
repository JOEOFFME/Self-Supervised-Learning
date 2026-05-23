import torch
import torch.nn as nn 
import torchvision.models as models 

class ResNetEncoder(nn.Module):
  """
    Modified ResNet-18 encoder for small images (CIFAR-10, 32x32).

    Two changes from standard ResNet:
    1. First conv layer: kernel 3x3 instead of 7x7, stride 1 instead of 2
       — preserves spatial resolution on small images
    2. Remove the first max pooling layer
       — standard ResNet would reduce 32x32 to 8x8 too early

    Output: a flat vector of size `out_dim` per image (default 512)
    """

  def __init__(self,out_dim=32):
    super(ResNetEncoder,self).__init__()

    resnet=models.resnet18(weights=None)
    #1st modification
    resnet.conv1=nn.Conv2d(
        in_channels=3,
        out_channels=64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False
    )
    #2nd modification
    resnet.maxpool=nn.Identity()

    #removing the final classification : we need only the representation/feature extractor
    self.encoder=nn.Sequential(*list(resnet.children()))[:-1] #the encoder is the whole modified model without the last layer

    self.out_dim=out_dim

  def forward(self,x):
    features=self.encoder(x)
    features=features.squeeze(-1).squeeze(-1)
    return features
