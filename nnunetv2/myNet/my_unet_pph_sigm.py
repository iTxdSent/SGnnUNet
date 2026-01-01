import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------
# Basic building blocks
# -------------------------
class BasicConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, dilation=1):
        super().__init__()
        padding = dilation  # 保持尺寸不变
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=padding, dilation=dilation, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            BasicConvBlock(in_ch, out_ch, stride=stride),
            BasicConvBlock(out_ch, out_ch, stride=1),
        )

    def forward(self, x):
        return self.conv(x)


# -------------------------
# PPH / SGIM (Improved)
# -------------------------
class PPH(nn.Module):
    """
    输入: High-Res Feat (x2) + Low-Res Feat (x4 upsampled)
    """
    def __init__(self, high_res_ch, low_res_ch, prior_ch=4):
        super().__init__()
        # 输入通道是两者之和
        in_ch = high_res_ch + low_res_ch 
        mid = max(in_ch // 2, 32)
        
        self.head = nn.Sequential(
            # 第一层融合特征
            nn.Conv2d(in_ch, mid, 3, padding=1, bias=False),
            nn.InstanceNorm2d(mid, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            
            # 第二层细化 (保持 dilation=2 以维持感受野)
            nn.Conv2d(mid, mid, 3, padding=2, dilation=2, bias=False),
            nn.InstanceNorm2d(mid, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            
            nn.Conv2d(mid, prior_ch, 1, bias=True),
        )

    def forward(self, x_high, x_low):
        # 1. 上采样 x_low 到 x_high 的尺寸
        x_low_up = F.interpolate(x_low, size=x_high.shape[-2:], mode='bilinear', align_corners=False)
        # 2. 拼接
        x_cat = torch.cat([x_high, x_low_up], dim=1)
        # 3. 预测
        return self.head(x_cat)


class SGIM(nn.Module):
    def __init__(self, feat_ch: int, prior_ch: int, prior_embed_ratio: int = 4):
        super().__init__()
        pe = max(feat_ch // prior_embed_ratio, 8)
        
        self.prior_proj = nn.Sequential(
            nn.Conv2d(prior_ch, pe, 1, bias=False),
            nn.InstanceNorm2d(pe, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        # 注意：这里不需要 fuse layer 降维了，因为我们不做 concat
        
        # 用于生成 bias 的卷积
        self.bias_gen = nn.Sequential(
            nn.Conv2d(pe, feat_ch, 1, bias=True),
            # 这里可以不加 Sigmoid，让它成为一个无界的 bias
            # 或者加 Tanh 限制幅度
        )
        
        # 门控参数，初始为 0
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, feat, prior_logits):
        # 1. 投影先验特征
        p = self.prior_proj(prior_logits)
        
        # 2. 生成偏置 (Bias)
        bias = self.bias_gen(p)
        
        # 3. 加性融合 (Additive Residual)
        # 即使 bias 是垃圾，只要 gamma 很小，或者 bias 均值为0，
        # 就不会像乘法那样直接把 feat 变成 0
        return feat + self.gamma * bias


# -------------------------
# Encoder / Decoder modules
# -------------------------
class MyEncoderWithPPHSGIM(nn.Module):
    def __init__(self, in_ch: int, filters, prior_channels: int = 4):
        super().__init__()
        self.filters = filters
        self.prior_channels = prior_channels

        self.enc0 = DoubleConv(in_ch,  filters[0], stride=1)
        self.enc1 = DoubleConv(filters[0], filters[1], stride=2)
        self.enc2 = DoubleConv(filters[1], filters[2], stride=2)
        
        # --- Encoder 继续 ---
        self.enc3 = DoubleConv(filters[2], filters[3], stride=2)
        self.enc4 = DoubleConv(filters[3], filters[4], stride=2)

        # --- 新版 PPH (G-PPH) ---
        # 放置在拿到 x4 之后计算，但预测的是 x2 分辨率的骨架
        # 输入: x2 (filters[2]) 和 x4 (filters[4])
        self.pph = PPH(high_res_ch=filters[2], low_res_ch=filters[4], prior_ch=prior_channels)

        # --- SGIM (改为 Additive，更安全) ---
        # 放置在 x3 和 x4
        self.sgim3 = SGIM(filters[3], prior_ch=prior_channels)
        self.sgim4 = SGIM(filters[4], prior_ch=prior_channels)

        self.enc5 = DoubleConv(filters[4], filters[5], stride=2)
        self.enc6 = DoubleConv(filters[5], filters[6], stride=2)
        self.bottleneck = DoubleConv(filters[6], filters[7], stride=2)

    def forward(self, x):
        x0 = self.enc0(x)          # 1x
        x1 = self.enc1(x0)         # 1/2
        x2 = self.enc2(x1)         # 1/4 (128x128) - 高分辨率特征
        
        x3_raw = self.enc3(x2)     # 1/8
        x4_raw = self.enc4(x3_raw) # 1/16 (32x32) - 强语义特征

        # -------------------------------------------------
        # 关键修改: Global-Guided PPH
        # 利用 x4 的语义去指导 x2 的细节
        # -------------------------------------------------
        prior_logits = self.pph(x_high=x2, x_low=x4_raw) # 输出尺寸与 x2 相同 (128x128)
        skel_logits = prior_logits[:, :1] 

        # --- SGIM 交互 (现在 PPH 是高分辨率的了！) ---
        
        # 1. 修正 x3 (PPH是 x2 尺度, x3 是 x2 下采样)
        # 将 PPH (128x128) 下采样到 x3 (64x64)
        p3_feat = F.interpolate(prior_logits, size=x3_raw.shape[-2:], mode='bilinear', align_corners=False)
        x3 = self.sgim3(x3_raw, p3_feat)

        # 2. 修正 x4 (PPH是 x2 尺度, x4 是 x2 下采样4倍)
        # 将 PPH (128x128) 下采样到 x4 (32x32)
        p4_feat = F.interpolate(prior_logits, size=x4_raw.shape[-2:], mode='bilinear', align_corners=False)
        x4 = self.sgim4(x4_raw, p4_feat)

        # 继续后续
        x5 = self.enc5(x4)
        x6 = self.enc6(x5)
        xb = self.bottleneck(x6)

        skips = (x0, x1, x2, x3, x4, x5, x6)
        return xb, skips, skel_logits


class MyDecoder(nn.Module):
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

        self.seg_heads = nn.ModuleList([
            nn.Conv2d(filters[0], num_classes, 1),
            nn.Conv2d(filters[1], num_classes, 1),
            nn.Conv2d(filters[2], num_classes, 1),
            nn.Conv2d(filters[3], num_classes, 1),
            nn.Conv2d(filters[4], num_classes, 1),
            nn.Conv2d(filters[5], num_classes, 1),
            nn.Conv2d(filters[6], num_classes, 1),
        ])

    @staticmethod
    def _match_size(x, ref):
        if x.shape[-2:] != ref.shape[-2:]:
            x = F.interpolate(x, size=ref.shape[-2:], mode='bilinear', align_corners=False)
        return x

    def forward(self, xb, skips):
        x0, x1, x2, x3, x4, x5, x6 = skips

        x = self.up6(xb)
        x = self._match_size(x, x6)
        x = torch.cat([x, x6], dim=1)
        d6 = self.dec6(x)

        x = self.up5(d6)
        x = self._match_size(x, x5)
        x = torch.cat([x, x5], dim=1)
        d5 = self.dec5(x)

        x = self.up4(d5)
        x = self._match_size(x, x4)
        x = torch.cat([x, x4], dim=1)
        d4 = self.dec4(x)

        x = self.up3(d4)
        x = self._match_size(x, x3)
        x = torch.cat([x, x3], dim=1)
        d3 = self.dec3(x)

        x = self.up2(d3)
        x = self._match_size(x, x2)
        x = torch.cat([x, x2], dim=1)
        d2 = self.dec2(x)

        x = self.up1(d2)
        x = self._match_size(x, x1)
        x = torch.cat([x, x1], dim=1)
        d1 = self.dec1(x)

        x = self.up0(d1)
        x = self._match_size(x, x0)
        x = torch.cat([x, x0], dim=1)
        d0 = self.dec0(x)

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
# Full network
# -------------------------
class MyUNetWithPPHSGIM(nn.Module):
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
        
        self.encoder = MyEncoderWithPPHSGIM(input_channels, filters, prior_channels=prior_channels)
        self.decoder = MyDecoder(filters, num_classes, deep_supervision=deep_supervision)
        self.inference_apply_nonlin = lambda x: torch.softmax(x, 1)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, a=0.01, mode='fan_out', nonlinearity='leaky_relu')
        elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
            if m.weight is not None: nn.init.constant_(m.weight, 1)
            if m.bias is not None: nn.init.constant_(m.bias, 0)

    def forward(self, x):
        xb, skips, skel_logits = self.encoder(x)
        seg_outputs = self.decoder(xb, skips)

        if self.training:
            return seg_outputs, skel_logits
        return seg_outputs