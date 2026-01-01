import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            BasicConvBlock(in_ch, out_ch, stride),
            BasicConvBlock(out_ch, out_ch, 1)
        )
    def forward(self, x):
        return self.conv(x)

class MyVanillaUNet(nn.Module):
    def __init__(self, input_channels, num_classes, deep_supervision=True):
        super().__init__()
        self.deep_supervision = deep_supervision
        
        # === 严格对齐 Log 中的配置 (8 Stages) ===
        # features_per_stage: [32, 64, 128, 256, 512, 512, 512, 512]
        filters = [32, 64, 128, 256, 512, 512, 512, 512]

        # === Encoder (下采样路径) ===
        # Stage 0: Stride=1 (不缩小)
        self.enc0 = DoubleConv(input_channels, filters[0], stride=1)
        # Stage 1: Stride=2 (1/2)
        self.enc1 = DoubleConv(filters[0], filters[1], stride=2)
        # Stage 2: Stride=2 (1/4)
        self.enc2 = DoubleConv(filters[1], filters[2], stride=2)
        # Stage 3: Stride=2 (1/8)
        self.enc3 = DoubleConv(filters[2], filters[3], stride=2)
        # Stage 4: Stride=2 (1/16)
        self.enc4 = DoubleConv(filters[3], filters[4], stride=2)
        # Stage 5: Stride=2 (1/32)
        self.enc5 = DoubleConv(filters[4], filters[5], stride=2)
        # Stage 6: Stride=2 (1/64)
        self.enc6 = DoubleConv(filters[5], filters[6], stride=2)
        
        # Stage 7 (Bottleneck): Stride=2 (1/128)
        self.bottleneck = DoubleConv(filters[6], filters[7], stride=2)

        # === Decoder (上采样路径) ===
        # Up 6 (对应 enc6)
        self.up6 = nn.ConvTranspose2d(filters[7], filters[6], kernel_size=2, stride=2)
        self.dec6 = DoubleConv(filters[6] + filters[6], filters[6], stride=1)

        # Up 5 (对应 enc5)
        self.up5 = nn.ConvTranspose2d(filters[6], filters[5], kernel_size=2, stride=2)
        self.dec5 = DoubleConv(filters[5] + filters[5], filters[5], stride=1)

        # Up 4 (对应 enc4)
        self.up4 = nn.ConvTranspose2d(filters[5], filters[4], kernel_size=2, stride=2)
        self.dec4 = DoubleConv(filters[4] + filters[4], filters[4], stride=1)

        # Up 3 (对应 enc3)
        self.up3 = nn.ConvTranspose2d(filters[4], filters[3], kernel_size=2, stride=2)
        self.dec3 = DoubleConv(filters[3] + filters[3], filters[3], stride=1)

        # Up 2 (对应 enc2)
        self.up2 = nn.ConvTranspose2d(filters[3], filters[2], kernel_size=2, stride=2)
        self.dec2 = DoubleConv(filters[2] + filters[2], filters[2], stride=1)

        # Up 1 (对应 enc1)
        self.up1 = nn.ConvTranspose2d(filters[2], filters[1], kernel_size=2, stride=2)
        self.dec1 = DoubleConv(filters[1] + filters[1], filters[1], stride=1)

        # Up 0 (对应 enc0)
        self.up0 = nn.ConvTranspose2d(filters[1], filters[0], kernel_size=2, stride=2)
        self.dec0 = DoubleConv(filters[0] + filters[0], filters[0], stride=1)

        # === Deep Supervision Heads ===
        # 官方会在 Decoder 的: 
        # dec0 (1x), dec1 (1/2), dec2 (1/4), dec3 (1/8), dec4 (1/16) 出结果
        # 通常只会出到 stride 1/16 甚至更低，但我们先配齐前5个
        self.seg_outputs = nn.ModuleList([
            nn.Conv2d(filters[0], num_classes, 1), # 1x
            nn.Conv2d(filters[1], num_classes, 1), # 1/2
            nn.Conv2d(filters[2], num_classes, 1), # 1/4
            nn.Conv2d(filters[3], num_classes, 1), # 1/8
            nn.Conv2d(filters[4], num_classes, 1)  # 1/16
        ])
        
        # 权重初始化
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
        # Encoder
        x0 = self.enc0(x)
        x1 = self.enc1(x0)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)
        x4 = self.enc4(x3)
        x5 = self.enc5(x4)
        x6 = self.enc6(x5)
        
        # Bottleneck
        x_bot = self.bottleneck(x6)

        # Decoder
        x = self.up6(x_bot)
        x = torch.cat([x, x6], dim=1)
        x = self.dec6(x) # -> 1/64

        x = self.up5(x)
        x = torch.cat([x, x5], dim=1)
        x = self.dec5(x) # -> 1/32

        x = self.up4(x)
        x = torch.cat([x, x4], dim=1)
        x_dec4 = self.dec4(x) # -> 1/16 (Output 4)

        x = self.up3(x_dec4)
        x = torch.cat([x, x3], dim=1)
        x_dec3 = self.dec3(x) # -> 1/8 (Output 3)

        x = self.up2(x_dec3)
        x = torch.cat([x, x2], dim=1)
        x_dec2 = self.dec2(x) # -> 1/4 (Output 2)

        x = self.up1(x_dec2)
        x = torch.cat([x, x1], dim=1)
        x_dec1 = self.dec1(x) # -> 1/2 (Output 1)

        x = self.up0(x_dec1)
        x = torch.cat([x, x0], dim=1)
        x_dec0 = self.dec0(x) # -> 1x (Output 0)

        if self.deep_supervision:
            return [
                self.seg_outputs[0](x_dec0),
                self.seg_outputs[1](x_dec1),
                self.seg_outputs[2](x_dec2),
                self.seg_outputs[3](x_dec3),
                self.seg_outputs[4](x_dec4)
            ]
        else:
            return self.seg_outputs[0](x_dec0)