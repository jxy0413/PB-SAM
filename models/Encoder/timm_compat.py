"""
Compatibility layer for timm library to handle version differences.
Implements SqueezeExcite and DepthwiseSeparableConv for newer timm versions.
"""

import torch
import torch.nn as nn
from typing import Optional, Callable

try:
    from timm.layers import create_conv2d, make_divisible, create_act_layer
except ImportError:
    from timm.models.layers import create_conv2d, make_divisible, create_act_layer


class SqueezeExcite(nn.Module):
    """Squeeze-and-Excitation block"""
    
    def __init__(
            self,
            in_chs,
            rd_ratio=0.25,
            rd_channels=None,
            act_layer=nn.ReLU,
            gate_layer=nn.Sigmoid,
            force_act_layer=None,
            rd_round_fn=None
    ):
        super(SqueezeExcite, self).__init__()
        if rd_channels is None:
            rd_round_fn = rd_round_fn or round
            rd_channels = rd_round_fn(in_chs * rd_ratio)
        act_layer = force_act_layer or act_layer
        self.fc1 = nn.Conv2d(in_chs, rd_channels, kernel_size=1, bias=True)
        self.act = create_act_layer(act_layer, inplace=True)
        self.fc2 = nn.Conv2d(rd_channels, in_chs, kernel_size=1, bias=True)
        self.gate = create_act_layer(gate_layer)

    def forward(self, x):
        x_se = x.mean((2, 3), keepdim=True)
        x_se = self.fc1(x_se)
        x_se = self.act(x_se)
        x_se = self.fc2(x_se)
        return x * self.gate(x_se)


class DepthwiseSeparableConv(nn.Module):
    """Depthwise Separable Convolution"""
    
    def __init__(
            self,
            in_chs,
            out_chs,
            dw_kernel_size=3,
            stride=1,
            dilation=1,
            pad_type='',
            padding='',
            bias=False,
            act_layer=nn.ReLU,
            noskip=False,
            pw_kernel_size=1,
            pw_act=False,
            se_layer=None,
            norm_layer=nn.BatchNorm2d,
            norm_kwargs=None,
            drop_path_rate=0.,
    ):
        super(DepthwiseSeparableConv, self).__init__()
        norm_kwargs = norm_kwargs or {}
        self.has_residual = (stride == 1 and in_chs == out_chs) and not noskip
        self.has_pw_act = pw_act
        self.drop_path_rate = drop_path_rate

        # Depthwise convolution
        self.conv_dw = create_conv2d(
            in_chs, in_chs, dw_kernel_size,
            stride=stride, dilation=dilation, padding=padding, depthwise=True
        )
        self.bn1 = norm_layer(in_chs, **norm_kwargs)
        self.act1 = create_act_layer(act_layer, inplace=True)

        # Squeeze-and-excitation
        if se_layer is not None:
            self.se = se_layer(in_chs, act_layer=act_layer)
        else:
            self.se = None

        # Pointwise convolution
        self.conv_pw = create_conv2d(in_chs, out_chs, pw_kernel_size, padding=padding, bias=bias)
        self.bn2 = norm_layer(out_chs, **norm_kwargs)
        self.act2 = create_act_layer(act_layer, inplace=True) if self.has_pw_act else nn.Identity()

    def forward(self, x):
        shortcut = x
        
        # Depthwise
        x = self.conv_dw(x)
        x = self.bn1(x)
        x = self.act1(x)

        # Squeeze-and-excitation
        if self.se is not None:
            x = self.se(x)

        # Pointwise
        x = self.conv_pw(x)
        x = self.bn2(x)
        x = self.act2(x)

        if self.has_residual:
            if self.drop_path_rate > 0.:
                try:
                    from timm.layers import DropPath
                except ImportError:
                    from timm.models.layers import DropPath
                x = DropPath(self.drop_path_rate)(x)
            x = x + shortcut
        
        return x


# Try to import from timm, fallback to our implementation
try:
    from timm.layers import SqueezeExcite as _SE
    from timm.layers import DepthwiseSeparableConv as _DSC
    # If import succeeds, use timm's version
    SqueezeExcite = _SE
    DepthwiseSeparableConv = _DSC
except (ImportError, AttributeError):
    # Use our implementation defined above
    pass

