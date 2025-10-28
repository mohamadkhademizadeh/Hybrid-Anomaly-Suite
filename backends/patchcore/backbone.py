import torch, torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

class FeatureExtractor(nn.Module):
    def __init__(self, layers=("layer2","layer3","layer4")):
        super().__init__()
        m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)
        self.layer1 = m.layer1
        self.layer2 = m.layer2
        self.layer3 = m.layer3
        self.layer4 = m.layer4
        self.layers = layers

    def forward(self, x):
        feats = {}
        x = self.stem(x)
        x = self.layer1(x); feats["layer1"] = x
        x = self.layer2(x); feats["layer2"] = x
        x = self.layer3(x); feats["layer3"] = x
        x = self.layer4(x); feats["layer4"] = x
        return {k: feats[k] for k in self.layers if k in feats}
