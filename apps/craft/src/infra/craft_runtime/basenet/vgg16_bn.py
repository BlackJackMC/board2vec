from collections import namedtuple

from torch import nn
from torch.nn import init
from torchvision import models


def init_weights(modules):
    for module in modules:
        if isinstance(module, nn.Conv2d):
            init.xavier_uniform_(module.weight.data)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.BatchNorm2d):
            module.weight.data.fill_(1)
            module.bias.data.zero_()
        elif isinstance(module, nn.Linear):
            module.weight.data.normal_(0, 0.01)
            module.bias.data.zero_()


class vgg16_bn(nn.Module):
    def __init__(self, pretrained=True, freeze=True):
        super().__init__()

        # CRAFT checkpoint contains the complete backbone weights.
        # Avoid downloading a separate ImageNet checkpoint.
        features = models.vgg16_bn(weights=None).features

        self.slice1 = nn.Sequential()
        self.slice2 = nn.Sequential()
        self.slice3 = nn.Sequential()
        self.slice4 = nn.Sequential()
        self.slice5 = nn.Sequential()

        for index in range(12):
            self.slice1.add_module(str(index), features[index])

        for index in range(12, 19):
            self.slice2.add_module(str(index), features[index])

        for index in range(19, 29):
            self.slice3.add_module(str(index), features[index])

        for index in range(29, 39):
            self.slice4.add_module(str(index), features[index])

        self.slice5 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(512, 1024, kernel_size=3, padding=6, dilation=6),
            nn.Conv2d(1024, 1024, kernel_size=1),
        )

        init_weights(self.slice5.modules())

        if freeze:
            for parameter in self.slice1.parameters():
                parameter.requires_grad = False

    def forward(self, x):
        h = self.slice1(x)
        relu2_2 = h

        h = self.slice2(h)
        relu3_2 = h

        h = self.slice3(h)
        relu4_3 = h

        h = self.slice4(h)
        relu5_3 = h

        h = self.slice5(h)

        outputs = namedtuple(
            "VggOutputs",
            ["fc7", "relu5_3", "relu4_3", "relu3_2", "relu2_2"],
        )

        return outputs(h, relu5_3, relu4_3, relu3_2, relu2_2)
