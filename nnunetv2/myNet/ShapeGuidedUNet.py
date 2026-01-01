import torch
from torch import nn
import numpy as np
from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
from dynamic_network_architectures.building_blocks.helper import get_matching_convtransp
from dynamic_network_architectures.building_blocks.simple_conv_blocks import StackedConvBlocks

class ShapeGuidedUNet(ResidualEncoderUNet):
    def __init__(self, input_channels, n_stages, features_per_stage, conv_op, kernel_sizes, strides,
                 n_conv_per_stage, num_classes, n_conv_per_stage_decoder, conv_bias=False,
                 norm_op=None, norm_op_kwargs=None, dropout_op=None, dropout_op_kwargs=None,
                 nonlin=None, nonlin_kwargs=None, deep_supervision=False, block=None,
                 bottleneck_channels=None, stem_channels=None):
        
        # 调用父类初始化
        super().__init__(input_channels, n_stages, features_per_stage, conv_op, kernel_sizes, strides,
                         n_conv_per_stage, num_classes, n_conv_per_stage_decoder, conv_bias,
                         norm_op, norm_op_kwargs, dropout_op, dropout_op_kwargs,
                         nonlin, nonlin_kwargs, deep_supervision, block,
                         bottleneck_channels, stem_channels)
        
        # [新增] 形状相关参数
        self.num_vessels = 2
        self.num_points = 128
        self.total_points = self.num_vessels * self.num_points # 256
        
        # [新增] 形状回归头 (Shape Regression Head)
        # 连接在 Bottleneck (Encoder输出) 上
        # features_per_stage[-1] 是 Bottleneck 的通道数
        bottleneck_features = features_per_stage[-1]
        
        self.shape_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), # (B, C, H, W) -> (B, C, 1, 1)
            nn.Flatten(),            # (B, C)
            nn.Linear(bottleneck_features, 512),
            nn.LeakyReLU(),
            nn.Linear(512, 512),
            nn.LeakyReLU(),
            nn.Linear(512, self.total_points * 2) # 输出 (B, 256*2)
        )
        
        # [新增] 形状引导投影 (Shape Guidance Projection)
        # 将形状特征投影回 Bottleneck 空间，引导分割
        self.guidance_proj = nn.Linear(512, bottleneck_features)

    def forward(self, x):
        # 1. Encoder Pass
        skips = self.encoder(x)
        bottleneck = skips[-1]
        
        # 2. Shape Branch
        # 提取全局特征
        global_feat = self.shape_head[0:2](bottleneck) # Pool + Flatten
        
        # 提取中间特征 (512维) 用于引导
        shape_feat = self.shape_head[2:5](global_feat) # Linear -> ReLU -> Linear
        
        # 预测坐标
        lmks_pred = self.shape_head[5:](shape_feat) # Last ReLU -> Linear
        lmks_pred = lmks_pred.view(-1, self.num_vessels, self.num_points, 2) # (B, 2, 128, 2)
        
        # 3. Feature Fusion (Shape Guidance)
        # 将 512维的形状特征投影回 Bottleneck 通道数
        guidance = self.guidance_proj(shape_feat) # (B, C)
        # 扩展并加到 Bottleneck 上 (Channel-wise attention like)
        guidance = guidance.unsqueeze(-1).unsqueeze(-1).expand_as(bottleneck)
        
        bottleneck_guided = bottleneck + guidance
        
        # 更新 skips 的最后一层 (Bottleneck)
        skips[-1] = bottleneck_guided
        
        # 4. Decoder Pass
        seg_output = self.decoder(skips)
        
        return seg_output, lmks_pred