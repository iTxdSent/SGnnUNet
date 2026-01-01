import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image  # 使用 PIL 读取 PNG
from nnunetv2.myNet.my_unet_pph_sigm import MyUNetWithPPHSGIM

# ================= 配置区域 (请修改这里) =================
# 1. 你的模型权重路径 (Fold 0 的 checkpoint)
CHECKPOINT_PATH = "/data0/users/liuxiangdong/code/nnUNet/nnUNet_results/Dataset131_BVSeg/nnUNetTrainer_MyNet__nnUNetPlans__2d/fold_0/checkpoint_final.pth"

# 2. 测试集图片路径 (指向你的 .png 文件)
TEST_IMAGE_PATH = "/data0/users/liuxiangdong/code/nnUNet/nnUNet_raw/Dataset131_BVSeg/imagesTs/105_0000.png"

# 3. 保存诊断图片的文件夹
OUTPUT_DIR = "./diagnosis_results_update4"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 4. 图像参数
NUM_CLASSES = 3
INPUT_CHANNELS = 3  # 根据此前的报错，你的模型权重是3通道的
# =======================================================

def load_model(checkpoint_path):
    print(f"Loading model from {checkpoint_path}...")
    model = MyUNetWithPPHSGIM(
        input_channels=INPUT_CHANNELS,
        num_classes=NUM_CLASSES,
        deep_supervision=False,
        prior_channels=4,
        filters=[32, 64, 128, 256, 512, 512, 512, 512]
    )
    
    # 加载权重
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    if 'network_weights' in checkpoint:
        weights = checkpoint['network_weights']
    else:
        weights = checkpoint
        
    new_weights = {}
    for k, v in weights.items():
        if k.startswith('module.'):
            new_weights[k[7:]] = v
        else:
            new_weights[k] = v
            
    model.load_state_dict(new_weights)
    model.eval()
    return model

def preprocess_image(image_path):
    print(f"Reading image {image_path}...")
    # 使用 PIL 读取
    img_pil = Image.open(image_path)
    
    # 转为 numpy
    img_data = np.array(img_pil)
    
    # 归一化 (Z-score) - 这对 nnUNet 很重要
    mean = np.mean(img_data)
    std = np.std(img_data)
    img_data_norm = (img_data - mean) / (std + 1e-8)
    
    # 转为 Tensor
    img_tensor = torch.from_numpy(img_data_norm).float()
    
    # --- 维度适配逻辑 ---
    # 目标: (1, 3, H, W)
    
    # 情况 1: (H, W) -> 灰度图
    if img_tensor.ndim == 2:
        img_tensor = img_tensor.unsqueeze(0) # (1, H, W)
        if INPUT_CHANNELS == 3:
            img_tensor = img_tensor.repeat(3, 1, 1) # (3, H, W)
            
    # 情况 2: (H, W, 3) -> RGB
    elif img_tensor.ndim == 3 and img_tensor.shape[2] == 3:
        img_tensor = img_tensor.permute(2, 0, 1) # (3, H, W)
    
    # 情况 3: (H, W, 4) -> RGBA (去 Alpha)
    elif img_tensor.ndim == 3 and img_tensor.shape[2] == 4:
        img_tensor = img_tensor[:, :, :3] # 取前3通道
        img_tensor = img_tensor.permute(2, 0, 1) # (3, H, W)

    # 增加 Batch 维度 -> (1, C, H, W)
    img_tensor = img_tensor.unsqueeze(0)
    
    print(f"Input Tensor Shape: {img_tensor.shape}")
    return img_tensor, np.array(img_pil) # 返回 tensor 用于推理，返回原始 array 用于绘图

def visualize(model, img_tensor, raw_img_data, save_name):
    with torch.no_grad():
        # 手动前向传播
        x = img_tensor
        xb, skips, skel_logits = model.encoder(x)
        seg_outputs = model.decoder(xb, skips)
        
        if isinstance(seg_outputs, list):
            seg_output = seg_outputs[0]
        else:
            seg_output = seg_outputs
            
        # 分割结果 Mask
        seg_prob = torch.softmax(seg_output, dim=1)
        seg_mask = torch.argmax(seg_prob, dim=1).squeeze().cpu().numpy()
        
        # 骨架热图 (上采样回原图尺寸)
        skel_logits_upsampled = torch.nn.functional.interpolate(
            skel_logits, size=img_tensor.shape[-2:], mode='bilinear', align_corners=False
        )
        skel_heatmap = torch.sigmoid(skel_logits_upsampled).squeeze().cpu().numpy()

    # --- 绘图 ---
    print("Plotting results...")
    plt.figure(figsize=(18, 6))
    
    # 处理用于显示的底图 (如果是 RGB，直接用；如果是灰度，保持原样)
    display_img = raw_img_data
    if display_img.ndim == 3 and display_img.shape[2] == 4:
        display_img = display_img[:, :, :3] # 去 Alpha
        
    # 1. 原图
    plt.subplot(1, 3, 1)
    plt.title("Original Image")
    if display_img.ndim == 2:
        plt.imshow(display_img, cmap='gray')
    else:
        plt.imshow(display_img)
    plt.axis('off')
    
    # 2. 预测分割 Mask 叠加
    plt.subplot(1, 3, 2)
    plt.title("Predicted Segmentation\n(Red=SVC, Blue=IVC)")
    if display_img.ndim == 2:
        plt.imshow(display_img, cmap='gray', alpha=0.6)
    else:
        plt.imshow(display_img, alpha=0.6)
        
    color_mask = np.zeros((*seg_mask.shape, 4)) # RGBA
    # SVC (Class 1) -> Red
    color_mask[seg_mask == 1] = [1, 0, 0, 0.5] 
    # IVC (Class 2) -> Blue
    color_mask[seg_mask == 2] = [0, 0, 1, 0.5] 
    
    plt.imshow(color_mask)
    plt.axis('off')
    
    # 3. PPH 骨架热图叠加
    plt.subplot(1, 3, 3)
    plt.title("PPH Skeleton Heatmap\n(Prior Knowledge)")
    if display_img.ndim == 2:
        plt.imshow(display_img, cmap='gray', alpha=0.4)
    else:
        plt.imshow(display_img, alpha=0.4)
        
    # 热图
    plt.imshow(skel_heatmap, cmap='jet', alpha=0.6, vmin=0, vmax=1)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.axis('off')
    
    save_path = os.path.join(OUTPUT_DIR, f"{save_name}.png")
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    print(f"Diagnosis saved to: {save_path}")
    plt.close()

if __name__ == "__main__":
    if os.path.exists(CHECKPOINT_PATH) and os.path.exists(TEST_IMAGE_PATH):
        model = load_model(CHECKPOINT_PATH)
        img_tensor, raw_img = preprocess_image(TEST_IMAGE_PATH)
        case_name = os.path.basename(TEST_IMAGE_PATH).split('.')[0]
        visualize(model, img_tensor, raw_img, case_name)
    else:
        print(f"Error: Check paths.\nCheckpoint: {os.path.exists(CHECKPOINT_PATH)}\nImage: {os.path.exists(TEST_IMAGE_PATH)}")