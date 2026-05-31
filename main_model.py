import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from models.block.Base import ChannelChecker
from models.block.Base import Conv1Relu
from models.Encoder.mobilesam import build_sam_vit_t
from models.Encoder.moat import moat_4
from models.Encoder.DFI import *
from models.Decoder.FPN import BalancedFPNNeck, FPNNeck, LightFPNNeck
try:
    from models.Decoder.AFPN_CARAFE import AFPN
except Exception:
    AFPN = None
from models.head.CSD import *
from models.head.FCN import *
from models.pb_modules import (
    CoarsePriorHead,
    FeatureAdapter,
    PriorToDensePrompt,
    StructureRefinementDecoder,
)


_VARIANT_RANK = {
    "v0": 0,
    "current": 0,
    "v1": 1,
    "v2": 2,
    "v3": 3,
    "v4": 4,
    "v5": 5,
    "v6": 6,
}


def _as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _get_bool(opt, name, default):
    value = getattr(opt, name, default)
    if value is None:
        return default
    return _as_bool(value)


def _get_int(opt, name, default):
    value = getattr(opt, name, default)
    if value is None:
        return default
    return int(value)


def _get_str(opt, name, default):
    value = getattr(opt, name, default)
    if value is None:
        return default
    return str(value)


class ChangeDetection(nn.Module):
    def __init__(self, opt):
        super().__init__()
        self.inplanes = int(re.sub(r"\D", "", opt.backbone.split("_")[-1]))
        self.num_classes = getattr(opt, 'num_classes', 7)

        self.variant = getattr(opt, "model_variant", getattr(opt, "variant", "v0")).lower()
        self.variant_rank = _VARIANT_RANK.get(self.variant, 0)

        self.use_pb = _get_bool(opt, 'use_pb', True)
        self.use_moat = _get_bool(opt, 'use_moat', self.variant_rank < 1)
        self.light_prior = _get_bool(opt, 'light_prior', self.variant_rank >= 2)
        self.share_prompt_projection = _get_bool(opt, 'share_prompt_projection', self.variant_rank >= 2)
        self.prompt_dim = _get_int(opt, 'prompt_dim', 128 if self.variant_rank >= 3 else 256)
        self.refiner_dim = _get_int(opt, 'refiner_dim', 128 if self.variant_rank >= 3 else self.prompt_dim)
        self.refiner_lightweight = _get_bool(opt, 'refiner_lightweight', self.variant_rank >= 3)
        self.interaction_stride = _get_int(opt, 'interaction_stride', 2 if self.variant_rank >= 4 else 1)
        self.depthwise_interaction = _get_bool(opt, 'depthwise_interaction', self.variant_rank >= 4)
        self.semantic_decoder = _get_str(opt, 'semantic_decoder', 'light' if self.variant_rank >= 5 else 'afpn').lower()
        self.light_head = _get_bool(opt, 'light_head', self.variant_rank >= 5)
        self.balanced_change_neck = _get_bool(opt, 'balanced_change_neck', self.variant_rank >= 5)
        self.light_change_neck = _get_bool(opt, 'light_change_neck', self.variant_rank >= 6)

        self._create_backbone(opt.backbone)
        self.check_channels = ChannelChecker(self.backbone, self.inplanes, opt.input_size)

        if self.use_moat:
            self.fusion4 = Transformer(self.inplanes * 8, self.inplanes * 8, 16, 16)
            self.conv4 = Conv1Relu(self.inplanes * 16, self.inplanes * 8)
        else:
            self.feature_adapters = nn.ModuleList([
                FeatureAdapter(self.inplanes),
                FeatureAdapter(self.inplanes * 2),
                FeatureAdapter(self.inplanes * 4),
                FeatureAdapter(self.inplanes * 8),
            ])

        self._create_neck(opt.neck)
        self._create_heads(opt.head)

        # ---- PB-SAM modules ----
        if self.use_pb:
            self.coarse_prior = CoarsePriorHead(self.inplanes, lightweight=self.light_prior)
            if self.share_prompt_projection:
                self.prompt_proj = PriorToDensePrompt(embed_dim=self.prompt_dim, lightweight=self.light_prior)
            else:
                self.prompt_chg = PriorToDensePrompt(embed_dim=self.prompt_dim, lightweight=self.light_prior)
                self.prompt_bd = PriorToDensePrompt(embed_dim=self.prompt_dim, lightweight=self.light_prior)
            self.struct_decoder = StructureRefinementDecoder(
                img_dim=256,
                embed_dim=self.refiner_dim,
                prompt_dim=self.prompt_dim,
                lightweight=self.refiner_lightweight,
            )

        pretrain = getattr(opt, 'pretrain', '')
        if isinstance(pretrain, str) and pretrain.endswith((".pt", ".pth")):
            self._init_weight(pretrain)

    def forward(self, xa, xb):
        _, _, h_input, w_input = xa.shape
        assert xa.shape == xb.shape, "The two images are not the same size, please check it."

        fa1, fa2, fa3, _, fa4 = self.backbone(xa)
        fb1, fb2, fb3, _, fb4 = self.backbone(xb)

        # save 256-ch MobileSAM/TinyViT image embeddings before channel projection
        if self.use_pb:
            img_embed_a = fa4
            img_embed_b = fb4

        fa1, fa2, fa3, fa4 = self.check_channels(fa1, fa2, fa3, fa4)
        fb1, fb2, fb3, fb4 = self.check_channels(fb1, fb2, fb3, fb4)

        if self.use_moat:
            _, _, _, fa42 = self.backbone2(xa)
            _, _, _, fb42 = self.backbone2(xb)

            inentity_a4 = fa4
            inentity_b4 = fb4
            fa4 = self.conv4(torch.cat([inentity_a4, self.fusion4(fa4, fa42)], 1))
            fb4 = self.conv4(torch.cat([inentity_b4, self.fusion4(fb4, fb42)], 1))
        else:
            fa1 = self.feature_adapters[0](fa1)
            fa2 = self.feature_adapters[1](fa2)
            fa3 = self.feature_adapters[2](fa3)
            fa4 = self.feature_adapters[3](fa4)
            fb1 = self.feature_adapters[0](fb1)
            fb2 = self.feature_adapters[1](fb2)
            fb3 = self.feature_adapters[2](fb3)
            fb4 = self.feature_adapters[3](fb4)

        ms_feats = fa1, fa2, fa3, fa4, fb1, fb2, fb3, fb4

        change = self.neck(ms_feats)
        change_s1 = self.senmantic_neck(ms_feats)
        change_s2 = self.senmantic_neck(ms_feats)

        out1, out2, out = self.head_forward(change, change_s1, change_s2, out_size=(h_input, w_input))

        if self.use_pb:
            diff_shallow = torch.abs(fa1 - fb1)
            L_chg, L_bd = self.coarse_prior(diff_shallow)

            H_e, W_e = img_embed_a.shape[2], img_embed_a.shape[3]
            if self.share_prompt_projection:
                E_dp_chg = self.prompt_proj(L_chg, (H_e, W_e))
                E_dp_bd = self.prompt_proj(L_bd, (H_e, W_e))
            else:
                E_dp_chg = self.prompt_chg(L_chg, (H_e, W_e))
                E_dp_bd = self.prompt_bd(L_bd, (H_e, W_e))

            P_ref_chg, P_ref_bd = self.struct_decoder(
                img_embed_a, img_embed_b, E_dp_chg, E_dp_bd,
                out_size=(h_input, w_input)
            )

            L_chg_full = F.interpolate(L_chg, (h_input, w_input), mode='bilinear', align_corners=False)
            L_bd_full = F.interpolate(L_bd, (h_input, w_input), mode='bilinear', align_corners=False)

            return out1, out2, out, L_chg_full, L_bd_full, P_ref_chg, P_ref_bd

        return out1, out2, out

    def head_forward(self, change, change_s1, change_s2, out_size):
        change_s1, change_s2 = self.CotSR(change_s1, change_s2)
        out, out1, out2 = self.head(change, change_s1, change_s2)

        out1 = F.interpolate(out1, size=out_size, mode='bilinear', align_corners=True)
        out2 = F.interpolate(out2, size=out_size, mode='bilinear', align_corners=True)
        out = F.interpolate(out, size=out_size, mode='bilinear', align_corners=True)

        return out1, out2, out

    def _init_weight(self, pretrain=''):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        if pretrain.endswith(('.pt', '.pth')):
            loaded = torch.load(pretrain, map_location='cpu')
            if isinstance(loaded, nn.DataParallel):
                loaded = loaded.module
            if isinstance(loaded, nn.Module):
                loaded_state = loaded.state_dict()
            elif isinstance(loaded, dict):
                loaded_state = loaded.get('state_dict', loaded)
            else:
                raise TypeError(f"Unsupported checkpoint format: {type(loaded)}")

            model_dict = self.state_dict()
            loaded_state = {
                k: v for k, v in loaded_state.items()
                if k in model_dict and tuple(v.shape) == tuple(model_dict[k].shape)
            }
            model_dict.update(loaded_state)
            self.load_state_dict(OrderedDict(model_dict), strict=True)
            print("=> ChangeDetection load {}/{} shape-matched items from: {}".format(
                len(loaded_state), len(model_dict), pretrain
            ))

    def _create_backbone(self, backbone):
        self.backbone = build_sam_vit_t()
        self.backbone2 = moat_4(use_window=True, num_classes=10) if self.use_moat else None

    def _create_neck(self, neck):
        if self.light_change_neck:
            self.neck = LightFPNNeck(self.inplanes, neck)
        elif self.balanced_change_neck:
            self.neck = BalancedFPNNeck(self.inplanes, neck)
        else:
            self.neck = FPNNeck(self.inplanes, neck)
        if self.semantic_decoder == 'light':
            self.senmantic_neck = LightFPNNeck(self.inplanes, neck)
        else:
            if AFPN is None:
                raise ImportError("AFPN requires models.Decoder.AFPN_CARAFE dependencies. "
                                  "Use --semantic-decoder light or --model-variant v5.")
            self.senmantic_neck = AFPN(self.inplanes)

    def _create_heads(self, head):
        self.head = FCNHead(self.inplanes, 1, num_classes=self.num_classes, lightweight=self.light_head)
        self.CotSR = CotSR(
            in_dim=self.inplanes,
            num_classes=self.inplanes,
            interaction_stride=self.interaction_stride,
            depthwise_local=self.depthwise_interaction,
        )
