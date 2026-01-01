import torch
import torch.nn as nn
import torch.nn.functional as F
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.utilities.helpers import softmax_helper_dim1

class SoftSkeletonize(nn.Module):
    """
    可微分的软骨架提取模块。
    利用 MaxPool 模拟形态学腐蚀和膨胀。
    """
    def __init__(self, num_iter=5):
        super(SoftSkeletonize, self).__init__()
        self.num_iter = num_iter

    def soft_erode(self, img):
        if len(img.shape) == 4: # 2D: (B, C, H, W)
            p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
            p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
            return torch.min(p1, p2)
        elif len(img.shape) == 5: # 3D: (B, C, D, H, W)
            p1 = -F.max_pool3d(-img, (3, 1, 1), (1, 1, 1), (1, 0, 0))
            p2 = -F.max_pool3d(-img, (1, 3, 1), (1, 1, 1), (0, 1, 0))
            p3 = -F.max_pool3d(-img, (1, 1, 3), (1, 1, 1), (0, 0, 1))
            return torch.min(torch.min(p1, p2), p3)

    def soft_dilate(self, img):
        if len(img.shape) == 4:
            return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))
        elif len(img.shape) == 5:
            return F.max_pool3d(img, (3, 3, 3), (1, 1, 1), (1, 1, 1))

    def soft_open(self, img):
        return self.soft_dilate(self.soft_erode(img))

    def forward(self, img):
        if self.num_iter == 0:
            return img
        img = self.soft_erode(img)
        for j in range(self.num_iter):
            img = self.soft_open(img)
        return img

class clDiceLoss(nn.Module):
    def __init__(self, iter_=3, smooth=1.0, exclude_background=True):
        super(clDiceLoss, self).__init__()
        self.iter = iter_
        self.smooth = smooth
        self.soft_skeletonize = SoftSkeletonize(num_iter=iter_)
        self.exclude_background = exclude_background

    def forward(self, y_pred, y_true):
        """
        y_pred: (B, C, H, W) - Softmax probabilities
        y_true: (B, 1, H, W) - Ground Truth Indices
        """
        # 1. 分辨率保护：如果特征图太小，强制返回 0 Loss，避免噪声干扰
        spatial_size = y_pred.shape[2:]
        if min(spatial_size) < 32: # 阈值可根据实际情况调整
            return torch.tensor(0.0, device=y_pred.device, requires_grad=True)

        # 2. 将 GT 转换为 One-hot (B, C, H, W)
        if y_true.shape[1] == 1:
            y_true_onehot = torch.zeros_like(y_pred)
            y_true_onehot.scatter_(1, y_true.long(), 1)
        else:
            y_true_onehot = y_true

        # 3. 如果需要，排除背景通道 (Channel 0)
        if self.exclude_background:
            y_pred = y_pred[:, 1:]
            y_true_onehot = y_true_onehot[:, 1:]

        # 4. 提取骨架 (Soft Skeletonization)
        # 注意：这里对 y_pred 和 y_true 都做软骨架化，保持对称性
        skel_pred = self.soft_skeletonize(y_pred)
        skel_true = self.soft_skeletonize(y_true_onehot)
        
        # 5. 计算 clDice
        # Tprec: 预测的骨架有多少落在 GT mask 内
        tprec = (torch.sum(torch.multiply(skel_pred, y_true_onehot), dim=(2, 3)) + self.smooth) / \
                (torch.sum(skel_pred, dim=(2, 3)) + self.smooth)

        # Tsens: 真实的骨架有多少落在预测 mask 内
        tsens = (torch.sum(torch.multiply(skel_true, y_pred), dim=(2, 3)) + self.smooth) / \
                (torch.sum(skel_true, dim=(2, 3)) + self.smooth)

        # clDice = 2 * (Tprec * Tsens) / (Tprec + Tsens)
        cl_dice = 1.0 - 2.0 * (tprec * tsens) / (tprec + tsens + 1e-8)
        
        return torch.mean(cl_dice)

class DC_and_CE_and_clDice_loss(nn.Module):
    """
    包装类：组合 DC + CE + clDice
    """
    def __init__(self, soft_dice_kwargs, ce_kwargs, weight_ce=1, weight_dice=1, weight_cldice=0.4, ignore_label=None):
        super(DC_and_CE_and_clDice_loss, self).__init__()
        self.weight_dice = weight_dice
        self.weight_ce = weight_ce
        self.weight_cldice = weight_cldice
        self.ignore_label = ignore_label

        # 复用 nnUNet 原生的 DC_and_CE_loss
        self.dc_ce = DC_and_CE_loss(soft_dice_kwargs, ce_kwargs, weight_ce, weight_dice, ignore_label=ignore_label)
        
        # 初始化 clDice
        # iter_=3 是针对 256px 左右的经验值；如果你的 Patch 很大，可以尝试 5
        self.cldice = clDiceLoss(iter_=3, smooth=1e-5, exclude_background=True)

    def forward(self, net_output, target):
        """
        net_output: (B, C, H, W) Logits
        target: (B, 1, H, W) Indices
        """
        # 1. 计算常规 Loss
        dc_ce_loss = self.dc_ce(net_output, target)
        
        # 2. 准备 clDice 输入 (需要 Softmax 后的概率)
        probs = softmax_helper_dim1(net_output)

        # 3. 计算 clDice Loss
        cldice_loss = self.cldice(probs, target)

        # 4. 加权求和
        return dc_ce_loss + self.weight_cldice * cldice_loss