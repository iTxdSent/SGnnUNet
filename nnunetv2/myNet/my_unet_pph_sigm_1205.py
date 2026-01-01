import torch
import torch.nn as nn
import torch.nn.functional as F
# -------------------------
# Basic building blocks
# -------------------------
class BasicConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            BasicConvBlock(in_ch, out_ch, stride),
            BasicConvBlock(out_ch, out_ch, 1),
        )

    def forward(self, x):
        return self.conv(x)


# -------------------------
# PPH / SGIM
# -------------------------
class PPH(nn.Module):
    """
    Prior Proposal Head
    输入: F2 (B, C2, H/4, W/4)
    输出: prior_logits (B, Cp, H/4, W/4)
      - prior_logits[:, :1] 作为 skeleton logits（辅助损失）
      - sigmoid(prior_logits) 作为 prior_prob（引导 SGIM）
    """
    def __init__(self, in_ch: int, prior_ch: int = 4):
        super().__init__()
        mid = max(in_ch // 2, 16)
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=1, bias=False),
            nn.InstanceNorm2d(mid, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(mid, prior_ch, 1, bias=True),
        )

    def forward(self, x):
        return self.head(x)


class SGIM(nn.Module):
    """
    Shape-Guided Interaction Module (轻量空间门控)
    feat' = feat + gamma * feat * sigmoid(attn(fuse([feat, proj(prior)])))
    gamma 初始=0 -> 训练起始等价 baseline，避免“先验噪声”强行带偏。
    """
    def __init__(self, feat_ch: int, prior_ch: int, prior_embed_ratio: int = 4):
        super().__init__()
        pe = max(feat_ch // prior_embed_ratio, 8)
        self.prior_proj = nn.Sequential(
            nn.Conv2d(prior_ch, pe, 1, bias=False),
            nn.InstanceNorm2d(pe, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(feat_ch + pe, feat_ch, 1, bias=False),
            nn.InstanceNorm2d(feat_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.attn = nn.Conv2d(feat_ch, 1, 1, bias=True)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, feat, prior):
        p = self.prior_proj(prior)
        x = torch.cat([feat, p], dim=1)
        x = self.fuse(x)
        a = torch.sigmoid(self.attn(x))  # (B,1,H,W)
        return feat + self.gamma * feat * a


# -------------------------
# Encoder / Decoder modules
# -------------------------
class MyEncoderWithPPHSGIM(nn.Module):
    """
    8-stage encoder:
      enc0..enc6 + bottleneck
    PPH at stage2 output (x2)
    SGIM at stage3/4 outputs (x3, x4)
    """
    def __init__(self, in_ch: int, filters, prior_channels: int = 4):
        super().__init__()
        self.filters = filters
        self.prior_channels = prior_channels

        self.enc0 = DoubleConv(in_ch,  filters[0], stride=1)
        self.enc1 = DoubleConv(filters[0], filters[1], stride=2)
        self.enc2 = DoubleConv(filters[1], filters[2], stride=2)

        self.pph = PPH(filters[2], prior_ch=prior_channels)

        self.enc3 = DoubleConv(filters[2], filters[3], stride=2)
        self.enc4 = DoubleConv(filters[3], filters[4], stride=2)

        self.sgim3 = SGIM(filters[3], prior_ch=prior_channels)
        self.sgim4 = SGIM(filters[4], prior_ch=prior_channels)

        self.enc5 = DoubleConv(filters[4], filters[5], stride=2)
        self.enc6 = DoubleConv(filters[5], filters[6], stride=2)
        self.bottleneck = DoubleConv(filters[6], filters[7], stride=2)

    def forward(self, x):
        x0 = self.enc0(x)          # 1x
        x1 = self.enc1(x0)         # 1/2
        x2 = self.enc2(x1)         # 1/4

        prior_logits = self.pph(x2)            # (B,Cp,H/4,W/4)
        prior_prob = torch.sigmoid(prior_logits)
        skel_logits = prior_logits[:, :1]      # (B,1,H/4,W/4)

        x3_raw = self.enc3(x2)      # 1/8
        p3 = F.interpolate(prior_prob, size=x3_raw.shape[-2:], mode='bilinear', align_corners=False)
        x3 = self.sgim3(x3_raw, p3)

        x4_raw = self.enc4(x3)      # 1/16
        p4 = F.interpolate(prior_prob, size=x4_raw.shape[-2:], mode='bilinear', align_corners=False)
        x4 = self.sgim4(x4_raw, p4)

        x5 = self.enc5(x4)          # 1/32
        x6 = self.enc6(x5)          # 1/64
        xb = self.bottleneck(x6)    # 1/128

        skips = (x0, x1, x2, x3, x4, x5, x6)
        return xb, skips, skel_logits


class MyDecoder(nn.Module):
    """
    decoder.deep_supervision 由 nnUNetTrainer.set_deep_supervision_enabled 控制。
    forward:
      - deep_supervision=True  -> 返回 list[logits]（高分辨率到低分辨率）
      - deep_supervision=False -> 返回 logits（最高分辨率）
    """
    def __init__(self, filters, num_classes: int, deep_supervision: bool = True):
        super().__init__()
        self.filters = filters
        self.deep_supervision = deep_supervision

        self.up6 = nn.ConvTranspose2d(filters[7], filters[6], kernel_size=2, stride=2)
        self.dec6 = DoubleConv(filters[6] + filters[6], filters[6], stride=1)

        self.up5 = nn.ConvTranspose2d(filters[6], filters[5], kernel_size=2, stride=2)
        self.dec5 = DoubleConv(filters[5] + filters[5], filters[5], stride=1)

        self.up4 = nn.ConvTranspose2d(filters[5], filters[4], kernel_size=2, stride=2)
        self.dec4 = DoubleConv(filters[4] + filters[4], filters[4], stride=1)

        self.up3 = nn.ConvTranspose2d(filters[4], filters[3], kernel_size=2, stride=2)
        self.dec3 = DoubleConv(filters[3] + filters[3], filters[3], stride=1)

        self.up2 = nn.ConvTranspose2d(filters[3], filters[2], kernel_size=2, stride=2)
        self.dec2 = DoubleConv(filters[2] + filters[2], filters[2], stride=1)

        self.up1 = nn.ConvTranspose2d(filters[2], filters[1], kernel_size=2, stride=2)
        self.dec1 = DoubleConv(filters[1] + filters[1], filters[1], stride=1)

        self.up0 = nn.ConvTranspose2d(filters[1], filters[0], kernel_size=2, stride=2)
        self.dec0 = DoubleConv(filters[0] + filters[0], filters[0], stride=1)

        # seg heads（给足够多；Trainer 会按 target list 长度截断）
        self.seg_heads = nn.ModuleList([
            nn.Conv2d(filters[0], num_classes, 1),  # 1x
            nn.Conv2d(filters[1], num_classes, 1),  # 1/2
            nn.Conv2d(filters[2], num_classes, 1),  # 1/4
            nn.Conv2d(filters[3], num_classes, 1),  # 1/8
            nn.Conv2d(filters[4], num_classes, 1),  # 1/16
            nn.Conv2d(filters[5], num_classes, 1),  # 1/32
            nn.Conv2d(filters[6], num_classes, 1),  # 1/64
        ])

    @staticmethod
    def _match_size(x, ref):
        # 防止某些奇数尺寸/插值导致 cat 失败（对你的 768x1024 通常不会，但加上更稳）
        if x.shape[-2:] != ref.shape[-2:]:
            x = F.interpolate(x, size=ref.shape[-2:], mode='bilinear', align_corners=False)
        return x

    def forward(self, xb, skips):
        x0, x1, x2, x3, x4, x5, x6 = skips

        x = self.up6(xb)
        x = self._match_size(x, x6)
        x = torch.cat([x, x6], dim=1)
        d6 = self.dec6(x)          # 1/64

        x = self.up5(d6)
        x = self._match_size(x, x5)
        x = torch.cat([x, x5], dim=1)
        d5 = self.dec5(x)          # 1/32

        x = self.up4(d5)
        x = self._match_size(x, x4)
        x = torch.cat([x, x4], dim=1)
        d4 = self.dec4(x)          # 1/16

        x = self.up3(d4)
        x = self._match_size(x, x3)
        x = torch.cat([x, x3], dim=1)
        d3 = self.dec3(x)          # 1/8

        x = self.up2(d3)
        x = self._match_size(x, x2)
        x = torch.cat([x, x2], dim=1)
        d2 = self.dec2(x)          # 1/4

        x = self.up1(d2)
        x = self._match_size(x, x1)
        x = torch.cat([x, x1], dim=1)
        d1 = self.dec1(x)          # 1/2

        x = self.up0(d1)
        x = self._match_size(x, x0)
        x = torch.cat([x, x0], dim=1)
        d0 = self.dec0(x)          # 1x

        if self.deep_supervision:
            return [
                self.seg_heads[0](d0),
                self.seg_heads[1](d1),
                self.seg_heads[2](d2),
                self.seg_heads[3](d3),
                self.seg_heads[4](d4),
                self.seg_heads[5](d5),
                self.seg_heads[6](d6),
            ]
        else:
            return self.seg_heads[0](d0)


# -------------------------
# Full network (nnUNet-compatible DS toggle)
# -------------------------
class MyUNetWithPPHSGIM(nn.Module):
    """
    nnUNetv2-compatible layout:
      - self.encoder
      - self.decoder (has .deep_supervision)
    forward:
      - train mode: returns (seg_outputs, skel_logits)
      - eval mode : returns seg_outputs only
    """
    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        deep_supervision: bool = True,
        prior_channels: int = 4,
        filters=None
    ):
        super().__init__()
        if filters is None:
            filters = [32, 64, 128, 256, 512, 512, 512, 512]
        assert len(filters) == 8, f"Expected 8-stage filters, got {len(filters)}"

        self.encoder = MyEncoderWithPPHSGIM(input_channels, filters, prior_channels=prior_channels)
        self.decoder = MyDecoder(filters, num_classes, deep_supervision=deep_supervision)

        # 可选：有些 nnUNet 推理路径会用到（不一定必须，但加上更稳）
        self.inference_apply_nonlin = lambda x: torch.softmax(x, 1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, a=0.01, mode='fan_out', nonlinearity='leaky_relu')
        elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
            if m.weight is not None:
                nn.init.constant_(m.weight, 1)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        xb, skips, skel_logits = self.encoder(x)
        seg_outputs = self.decoder(xb, skips)

        # 训练时给 Trainer 额外提供 skel_logits 用于辅助损失；验证/推理不返回，避免破坏 nnUNet 流程
        if self.training:
            return seg_outputs, skel_logits
        return seg_outputs
