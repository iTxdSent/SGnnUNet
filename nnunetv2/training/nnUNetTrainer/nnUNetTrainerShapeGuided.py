import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager
from torch import nn
import numpy as np
from nnunetv2.myNet.ShapeGuidedUNet import ShapeGuidedUNet
from batchgenerators.utilities.file_and_folder_operations import join

from batchgenerators.transforms.abstract_transforms import Compose
from batchgenerators.transforms.spatial_transforms import SpatialTransform, MirrorTransform
from batchgenerators.transforms.color_transforms import BrightnessMultiplicativeTransform, \
    ContrastAugmentationTransform, GammaTransform
from batchgenerators.transforms.noise_transforms import GaussianNoiseTransform, GaussianBlurTransform
from batchgenerators.transforms.utility_transforms import RemoveLabelTransform, RenameTransform, NumpyToTensor

from nnunetv2.training.data_augmentation.custom_transforms.deep_supervision_donwsampling import \
    DownsampleSegForDSTransform2
from nnunetv2.training.loss.dice import get_tp_fp_fn_tn # 引入评估所需的函数

# 引入 Block 类
from dynamic_network_architectures.building_blocks.residual import BasicBlockD

class nnUNetTrainerShapeGuided(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.lambda_shape = 0.5 

    # ================= 1. 构建网络 =================
    @staticmethod
    def build_network_architecture(architecture_class_name,
                                   arch_init_kwargs,
                                   arch_init_kwargs_req_import,
                                   num_input_channels,
                                   num_output_channels,
                                   enable_deep_supervision=True,
                                   *args, **kwargs) -> nn.Module:
        
        kernel_sizes = arch_init_kwargs['kernel_sizes']
        strides = arch_init_kwargs['strides']
        features_per_stage = arch_init_kwargs['features_per_stage']
        n_stages = len(kernel_sizes)

        if 'n_conv_per_stage_encoder' in arch_init_kwargs:
            n_conv_encoder = arch_init_kwargs['n_conv_per_stage_encoder']
        elif 'n_blocks_per_stage' in arch_init_kwargs:
            n_conv_encoder = arch_init_kwargs['n_blocks_per_stage']
        else:
            print("WARNING: Defaulting n_conv_encoder to [2]*n_stages")
            n_conv_encoder = [2] * n_stages

        block = BasicBlockD 

        model = ShapeGuidedUNet(
            input_channels=num_input_channels,
            n_stages=n_stages,
            features_per_stage=features_per_stage,
            conv_op=nn.Conv2d,
            kernel_sizes=kernel_sizes,
            strides=strides,
            n_conv_per_stage=n_conv_encoder,
            num_classes=num_output_channels,
            n_conv_per_stage_decoder=arch_init_kwargs['n_conv_per_stage_decoder'],
            conv_bias=True,
            norm_op=nn.InstanceNorm2d,
            norm_op_kwargs={'eps': 1e-5, 'affine': True},
            dropout_op=None,
            dropout_op_kwargs=None,
            nonlin=nn.LeakyReLU,
            nonlin_kwargs={'inplace': True},
            deep_supervision=enable_deep_supervision,
            block=block, 
            stem_channels=None
        )
        return model

    # ================= 2. 重写 Train Step =================
    def train_step(self, batch: dict) -> dict:
        data = batch['data']
        target = batch['target']
        
        lmks_gt_list = batch['target_lmks'] 
        lmks_mask = batch['target_lmks_mask'] 
        
        B = len(lmks_gt_list)
        lmks_gt_tensor = torch.zeros((B, 2, 128, 2), device=self.device)
        for i in range(B):
            pts = lmks_gt_list[i] 
            lmks_gt_tensor[i] = torch.from_numpy(pts.reshape(2, 128, 2)).to(self.device)

        lmks_mask_tensor = torch.from_numpy(lmks_mask).to(self.device)

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad()

        with torch.autocast(self.device.type, enabled=True):
            output_seg, output_lmks = self.network(data)
            l_seg = self.loss(output_seg, target)
            mse_loss = nn.functional.mse_loss(output_lmks, lmks_gt_tensor, reduction='none')
            mask_expanded = lmks_mask_tensor.view(B, 2, 1, 1)
            mse_loss = mse_loss * mask_expanded
            l_shape = mse_loss.mean()
            l_total = l_seg + self.lambda_shape * l_shape

        self.grad_scaler.scale(l_total).backward()
        self.grad_scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
        self.grad_scaler.step(self.optimizer)
        self.grad_scaler.update()
        
        return {'loss': l_total.detach().cpu().numpy(), 'loss_shape': l_shape.detach().cpu().numpy()}

    # ================= 3. 重写 Validation Step (新增) =================
    def validation_step(self, batch: dict) -> dict:
        data = batch['data']
        target = batch['target']

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        with torch.autocast(self.device.type, enabled=True):
            # [关键] 解包输出
            output_seg, output_lmks = self.network(data)
            del data
            
            # 验证时我们通常只关心分割 Loss 和 Dice，形状 Loss 仅作参考或忽略
            l = self.loss(output_seg, target)

        # 后续评估逻辑复制自基类，但针对 output_seg 操作
        if self.enable_deep_supervision:
            output_seg = output_seg[0]
            target = target[0]

        axes = [0] + list(range(2, output_seg.ndim))

        if self.label_manager.has_regions:
            predicted_segmentation_onehot = (torch.sigmoid(output_seg) > 0.5).long()
        else:
            # no need for softmax
            output_seg_max = output_seg.argmax(1)[:, None]
            predicted_segmentation_onehot = torch.zeros(output_seg.shape, device=output_seg.device, dtype=torch.float32)
            predicted_segmentation_onehot.scatter_(1, output_seg_max, 1)
            del output_seg_max

        if self.label_manager.has_ignore_label:
            if not self.label_manager.has_regions:
                mask = (target != self.label_manager.ignore_label).float()
                target[target == self.label_manager.ignore_label] = 0
            else:
                if target.dtype == torch.bool:
                    mask = ~target[:, -1:]
                else:
                    mask = 1 - target[:, -1:]
                target = target[:, :-1]
        else:
            mask = None

        tp, fp, fn, _ = get_tp_fp_fn_tn(predicted_segmentation_onehot, target, axes=axes, mask=mask)

        tp_hard = tp.detach().cpu().numpy()
        fp_hard = fp.detach().cpu().numpy()
        fn_hard = fn.detach().cpu().numpy()
        if not self.label_manager.has_regions:
            tp_hard = tp_hard[1:]
            fp_hard = fp_hard[1:]
            fn_hard = fn_hard[1:]

        return {'loss': l.detach().cpu().numpy(), 'tp_hard': tp_hard, 'fp_hard': fp_hard, 'fn_hard': fn_hard}

    # ================= 4. 重写数据增强 =================
    @staticmethod
    def get_training_transforms(patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes, do_dummy_2d_data_aug,
                                order_resampling_data=3, order_resampling_seg=1,
                                border_val_seg=-1, use_mask_for_norm=None,
                                is_cascaded=False, foreground_labels=None,
                                regions=None, ignore_label=None):
        tr_transforms = []
        
        rot_x = 0
        rot_y = 0
        rot_z = 0
        if isinstance(rotation_for_DA, dict):
            rot_x = rotation_for_DA.get('x', 0)
            rot_y = rotation_for_DA.get('y', 0)
            rot_z = rotation_for_DA.get('z', 0)
        elif isinstance(rotation_for_DA, (tuple, list)):
            if len(rotation_for_DA) >= 1: rot_x = rotation_for_DA[0]
            if len(rotation_for_DA) >= 2: rot_y = rotation_for_DA[1]
            if len(rotation_for_DA) >= 3: rot_z = rotation_for_DA[2]
        else:
            rot_x = 180

        tr_transforms.append(SpatialTransform(
            patch_size, patch_center_dist_from_border=None,
            do_elastic_deform=False, 
            alpha=(0, 0), sigma=(0, 0),
            do_rotation=True, 
            angle_x=(-rot_x / 360 * 2. * np.pi, rot_x / 360 * 2. * np.pi),
            angle_y=(-rot_y / 360 * 2. * np.pi, rot_y / 360 * 2. * np.pi),
            angle_z=(-rot_z / 360 * 2. * np.pi, rot_z / 360 * 2. * np.pi),
            do_scale=True, scale=(0.7, 1.4),
            border_mode_data="constant", border_cval_data=0,
            border_mode_seg="constant", border_cval_seg=border_val_seg,
            order_data=order_resampling_data, order_seg=order_resampling_seg,
            random_crop=False, 
            p_el_per_sample=0, p_scale_per_sample=0.2, p_rot_per_sample=0.2,
            independent_scale_for_each_axis=False,
            data_key="image", label_key="segmentation", p_rot_per_axis=1
        ))

        tr_transforms.append(GaussianNoiseTransform(p_per_sample=0.1, data_key="image"))
        tr_transforms.append(BrightnessMultiplicativeTransform(multiplier_range=(0.75, 1.25), p_per_sample=0.15, data_key="image"))
        if mirror_axes is not None and len(mirror_axes) > 0:
            tr_transforms.append(MirrorTransform(mirror_axes, data_key="image", label_key="segmentation"))

        # 处理 -1 label
        tr_transforms.append(RemoveLabelTransform(-1, 0, input_key="segmentation", output_key="segmentation"))

        tr_transforms.append(RenameTransform('image', 'data', True))
        tr_transforms.append(RenameTransform('segmentation', 'target', True))
        
        if deep_supervision_scales is not None:
             tr_transforms.append(DownsampleSegForDSTransform2(deep_supervision_scales, 0, input_key='target',
                                                              output_key='target'))

        tr_transforms.append(NumpyToTensor(['data', 'target'], 'float'))
        return Compose(tr_transforms)

    @staticmethod
    def get_validation_transforms(deep_supervision_scales, is_cascaded=False, foreground_labels=None,
                                  regions=None, ignore_label=None):
        val_transforms = []
        val_transforms.append(RemoveLabelTransform(-1, 0, input_key="segmentation", output_key="segmentation"))
        val_transforms.append(RenameTransform('image', 'data', True))
        val_transforms.append(RenameTransform('segmentation', 'target', True))
        if deep_supervision_scales is not None:
            val_transforms.append(DownsampleSegForDSTransform2(deep_supervision_scales, 0, input_key='target',
                                                             output_key='target'))
        val_transforms.append(NumpyToTensor(['data', 'target'], 'float'))
        return Compose(val_transforms)