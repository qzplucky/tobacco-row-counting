# networks/deeplabv3plus.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet
from torchvision.models.resnet import ResNet50_Weights


def _conv_bn_relu(in_ch, out_ch, k=3, s=1, p=1, d=1):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, dilation=d, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class ASPP(nn.Module):
    """
    Atrous Spatial Pyramid Pooling
    rates: for output_stride=16 -> [6,12,18], for output_stride=8 -> [12,24,36]
    """
    def __init__(self, in_ch, out_ch=256, rates=(6, 12, 18), dropout=0.1):
        super().__init__()
        self.b0 = _conv_bn_relu(in_ch, out_ch, k=1, s=1, p=0, d=1)
        self.b1 = _conv_bn_relu(in_ch, out_ch, k=3, s=1, p=rates[0], d=rates[0])
        self.b2 = _conv_bn_relu(in_ch, out_ch, k=3, s=1, p=rates[1], d=rates[1])
        self.b3 = _conv_bn_relu(in_ch, out_ch, k=3, s=1, p=rates[2], d=rates[2])

        '''self.img_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            _conv_bn_relu(in_ch, out_ch, k=1, s=1, p=0, d=1),
        )'''

        self.img_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

        self.project = nn.Sequential(
            _conv_bn_relu(out_ch * 5, out_ch, k=1, s=1, p=0, d=1),
            nn.Dropout(p=dropout),
        )

    def forward(self, x):
        h, w = x.shape[-2:]
        y0 = self.b0(x)
        y1 = self.b1(x)
        y2 = self.b2(x)
        y3 = self.b3(x)
        y4 = self.img_pool(x)
        y4 = F.interpolate(y4, size=(h, w), mode="bilinear", align_corners=False)
        y = torch.cat([y0, y1, y2, y3, y4], dim=1)
        return self.project(y)


class ResNetBackbone(nn.Module):
    """
    Return:
      - low_level: layer1 output (OS=4, channels=256 for resnet50)
      - high_level: layer4 output (OS=16 or OS=8, channels=2048 for resnet50)
    """
    def __init__(self, in_channels=3, pretrained=True, output_stride=16):
        super().__init__()
        if output_stride == 16:
            replace_stride_with_dilation = [False, False, True]   # layer4 dilated -> OS16
        elif output_stride == 8:
            replace_stride_with_dilation = [False, True, True]    # layer3+4 dilated -> OS8
        else:
            raise ValueError("output_stride must be 8 or 16")

        weights = ResNet50_Weights.DEFAULT if pretrained else None
        base = resnet.resnet50(weights=weights, replace_stride_with_dilation=replace_stride_with_dilation)

        # adapt first conv to arbitrary in_channels
        if in_channels != 3:
            old = base.conv1
            new = nn.Conv2d(in_channels, old.out_channels, kernel_size=old.kernel_size,
                            stride=old.stride, padding=old.padding, bias=False)

            if pretrained:
                # use mean over RGB weights then replicate (keeps scale roughly stable)
                w = old.weight.data
                w_mean = w.mean(dim=1, keepdim=True)  # [64,1,7,7]
                new.weight.data = w_mean.repeat(1, in_channels, 1, 1)
                new.weight.data *= (3.0 / float(in_channels))
            else:
                nn.init.kaiming_normal_(new.weight, mode="fan_out", nonlinearity="relu")

            base.conv1 = new

        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool

        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        low = self.layer1(x)       # OS=4
        x = self.layer2(low)       # OS=8
        x = self.layer3(x)         # OS=16 or OS=8 (if dilated)
        high = self.layer4(x)      # OS=16 or OS=8
        return low, high


class DeepLabV3Plus(nn.Module):
    """
    DeepLabV3+ for binary segmentation (num_classes=1) by default.
    Output: logits (N, num_classes, H, W)
    """
    def __init__(self, in_channels=3, num_classes=1, output_stride=16,
                 backbone_pretrained=True, aspp_out=256, decoder_out=256, dropout=0.1):
        super().__init__()
        self.output_stride = output_stride
        self.backbone = ResNetBackbone(in_channels=in_channels,
                                       pretrained=backbone_pretrained,
                                       output_stride=output_stride)

        # rates depend on output_stride
        rates = (6, 12, 18) if output_stride == 16 else (12, 24, 36)
        self.aspp = ASPP(in_ch=2048, out_ch=aspp_out, rates=rates, dropout=dropout)

        # low-level feature reduction (ResNet50 layer1 channels=256)
        self.low_reduce = nn.Sequential(
            nn.Conv2d(256, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )

        self.decoder = nn.Sequential(
            _conv_bn_relu(aspp_out + 48, decoder_out, k=3, p=1),
            _conv_bn_relu(decoder_out, decoder_out, k=3, p=1),
            nn.Dropout(p=dropout),
        )

        self.classifier = nn.Conv2d(decoder_out, num_classes, kernel_size=1)

    def forward(self, x):
        in_h, in_w = x.shape[-2:]
        low, high = self.backbone(x)
        high = self.aspp(high)

        low = self.low_reduce(low)
        high = F.interpolate(high, size=low.shape[-2:], mode="bilinear", align_corners=False)

        y = torch.cat([high, low], dim=1)
        y = self.decoder(y)
        y = self.classifier(y)

        y = F.interpolate(y, size=(in_h, in_w), mode="bilinear", align_corners=False)
        return y
