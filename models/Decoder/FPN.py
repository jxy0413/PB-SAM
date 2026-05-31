import torch
import torch.nn as nn
from models.block.Base import Conv3Relu
from models.block.Base import DepthwiseSeparableConv3Relu
from models.block.Drop import DropBlock


def _make_divisible(value, divisor=32):
    return max(divisor, int(round(value / divisor) * divisor))


class FPNNeck(nn.Module):
    def __init__(self, inplanes, neck_name='fpn+ppm+fuse'):
        super().__init__()
        self.stage1_Conv1 = Conv3Relu(inplanes * 2, inplanes)  
        self.stage2_Conv1 = Conv3Relu(inplanes * 4, inplanes * 2)  
        self.stage3_Conv1 = Conv3Relu(inplanes * 8, inplanes * 4)  
        self.stage4_Conv1 = Conv3Relu(inplanes * 16, inplanes * 8)  

        self.stage2_Conv_after_up = Conv3Relu(inplanes * 2, inplanes)
        self.stage3_Conv_after_up = Conv3Relu(inplanes * 4, inplanes * 2)
        self.stage4_Conv_after_up = Conv3Relu(inplanes * 8, inplanes * 4)

        self.stage1_Conv2 = Conv3Relu(inplanes * 2, inplanes)
        self.stage2_Conv2 = Conv3Relu(inplanes * 4, inplanes * 2)
        self.stage3_Conv2 = Conv3Relu(inplanes * 8, inplanes * 4)

        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.up4 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
        self.up8 = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=True)
        self.d2 = Conv3Relu(inplanes * 2, inplanes)
        self.d3 = Conv3Relu(inplanes * 4, inplanes)
        self.d4 = Conv3Relu(inplanes * 8, inplanes)

        if "drop" in neck_name:
            rate, size, step = (0.15, 7, 30)
            self.drop = DropBlock(rate=rate, size=size, step=step)
        else:
            self.drop = DropBlock(rate=0, size=0, step=0)

    def forward(self, ms_feats):
        fa1, fa2, fa3, fa4, fb1, fb2, fb3, fb4 = ms_feats
        [fa1, fa2, fa3, fa4, fb1, fb2, fb3, fb4] = self.drop([fa1, fa2, fa3, fa4, fb1, fb2, fb3, fb4])  

        change1 = self.stage1_Conv1(torch.cat([fa1, fb1], 1)) 
        change2 = self.stage2_Conv1(torch.cat([fa2, fb2], 1)) 
        change3 = self.stage3_Conv1(torch.cat([fa3, fb3], 1))  
        change4 = self.stage4_Conv1(torch.cat([fa4, fb4], 1))  

        change3_2 = self.stage4_Conv_after_up(self.up(change4))
        change3 = self.stage3_Conv2(torch.cat([change3, change3_2], 1))
        change2_2 = self.stage3_Conv_after_up(self.up(change3))
        change2 = self.stage2_Conv2(torch.cat([change2, change2_2], 1))
        change1_2 = self.stage2_Conv_after_up(self.up(change2))
        change1 = self.stage1_Conv2(torch.cat([change1, change1_2], 1))

        return change1


class BalancedFPNNeck(nn.Module):
    """
    Medium-width FPN for the V5 model.

    It keeps standard 3x3 convolutional fusion for the binary-change branch,
    but narrows the expensive high-level stages to target about 20M parameters
    for the full PB-SAM V5 model.
    """

    def __init__(self, inplanes, neck_name='balanced_fpn'):
        super().__init__()
        c1 = inplanes
        c2 = _make_divisible(inplanes * 4 / 3)
        c3 = _make_divisible(inplanes * 7 / 3)
        c4 = _make_divisible(inplanes * 14 / 3)

        self.stage1_Conv1 = Conv3Relu(inplanes * 2, c1)
        self.stage2_Conv1 = Conv3Relu(inplanes * 4, c2)
        self.stage3_Conv1 = Conv3Relu(inplanes * 8, c3)
        self.stage4_Conv1 = Conv3Relu(inplanes * 16, c4)

        self.stage4_Conv_after_up = Conv3Relu(c4, c3)
        self.stage3_Conv_after_up = Conv3Relu(c3, c2)
        self.stage2_Conv_after_up = Conv3Relu(c2, c1)

        self.stage3_Conv2 = Conv3Relu(c3 * 2, c3)
        self.stage2_Conv2 = Conv3Relu(c2 * 2, c2)
        self.stage1_Conv2 = Conv3Relu(c1 * 2, c1)

        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        if "drop" in neck_name:
            self.drop = DropBlock(rate=0.15, size=7, step=30)
        else:
            self.drop = DropBlock(rate=0, size=0, step=0)

    def forward(self, ms_feats):
        fa1, fa2, fa3, fa4, fb1, fb2, fb3, fb4 = ms_feats
        [fa1, fa2, fa3, fa4, fb1, fb2, fb3, fb4] = self.drop([fa1, fa2, fa3, fa4, fb1, fb2, fb3, fb4])

        change1 = self.stage1_Conv1(torch.cat([fa1, fb1], 1))
        change2 = self.stage2_Conv1(torch.cat([fa2, fb2], 1))
        change3 = self.stage3_Conv1(torch.cat([fa3, fb3], 1))
        change4 = self.stage4_Conv1(torch.cat([fa4, fb4], 1))

        change3_2 = self.stage4_Conv_after_up(self.up(change4))
        change3 = self.stage3_Conv2(torch.cat([change3, change3_2], 1))
        change2_2 = self.stage3_Conv_after_up(self.up(change3))
        change2 = self.stage2_Conv2(torch.cat([change2, change2_2], 1))
        change1_2 = self.stage2_Conv_after_up(self.up(change2))
        change1 = self.stage1_Conv2(torch.cat([change1, change1_2], 1))

        return change1


class LightFPNNeck(nn.Module):
    """
    Lightweight FPN-style neck using depthwise separable convolutions.
    It preserves the FPNNeck input/output contract but is cheaper than AFPN/CARAFE
    and can also replace the binary-change FPN if needed.
    """

    def __init__(self, inplanes, neck_name='light_fpn'):
        super().__init__()
        conv = DepthwiseSeparableConv3Relu
        self.stage1_Conv1 = conv(inplanes * 2, inplanes)
        self.stage2_Conv1 = conv(inplanes * 4, inplanes * 2)
        self.stage3_Conv1 = conv(inplanes * 8, inplanes * 4)
        self.stage4_Conv1 = conv(inplanes * 16, inplanes * 8)

        self.lat4 = nn.Conv2d(inplanes * 8, inplanes, 1, bias=False)
        self.lat3 = nn.Conv2d(inplanes * 4, inplanes, 1, bias=False)
        self.lat2 = nn.Conv2d(inplanes * 2, inplanes, 1, bias=False)
        self.lat1 = nn.Conv2d(inplanes, inplanes, 1, bias=False)
        self.smooth = conv(inplanes, inplanes)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        if "drop" in neck_name:
            self.drop = DropBlock(rate=0.15, size=7, step=30)
        else:
            self.drop = DropBlock(rate=0, size=0, step=0)

    def forward(self, ms_feats):
        fa1, fa2, fa3, fa4, fb1, fb2, fb3, fb4 = ms_feats
        [fa1, fa2, fa3, fa4, fb1, fb2, fb3, fb4] = self.drop([fa1, fa2, fa3, fa4, fb1, fb2, fb3, fb4])

        c1 = self.stage1_Conv1(torch.cat([fa1, fb1], 1))
        c2 = self.stage2_Conv1(torch.cat([fa2, fb2], 1))
        c3 = self.stage3_Conv1(torch.cat([fa3, fb3], 1))
        c4 = self.stage4_Conv1(torch.cat([fa4, fb4], 1))

        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + self.up(p4)
        p2 = self.lat2(c2) + self.up(p3)
        p1 = self.lat1(c1) + self.up(p2)
        return self.smooth(p1)
