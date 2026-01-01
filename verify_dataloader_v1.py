import sys
import numpy as np
import matplotlib.pyplot as plt

# [重要] 修改为你的 nnUNet 代码所在的根目录
sys.path.append("/data0/users/liuxiangdong/code/nnUSPGNet") 

# 假设你的代码结构可以直接 import
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetNumpy
# 如果没有 DataLoader2D 的独立文件，可能需要根据实际 import 路径调整
# from nnunetv2.training.dataloading.data_loader_2d import nnUNetDataLoader2D 

def verify():
    # 1. 配置路径
    folder = "/data0/users/liuxiangdong/data/nnUNetV2/nnUNet_preprocessed/Dataset131_BVSeg/nnUNetPlans_2d"
    case_id = "131" # 填一个存在的病例 ID (不要带 .npy)

    # 2. 测试 Dataset
    print("=== Testing Dataset Load ===")
    dataset = nnUNetDatasetNumpy(folder)
    
    # 手动触发 load_case
    # 构造一个假 key (根据你的代码逻辑，dataset[key] 需要返回 entry)
    # 这里我们直接调用 load_case，如果它依赖 self[key]，我们需要先确保 dataset 初始化载入了数据
    # V1 dataset 初始化时通常会读取 dataset_properties.pkl 或类似文件
    
    # 简单 Hack: 直接模拟 load_case 内部逻辑所需的 entry
    dataset.dataset = {case_id: {
        'data_file': f"{folder}/{case_id}.npz",
        'properties': {}
    }}
    
    try:
        data, seg, props, lmks = dataset.load_case(case_id)
        print("✅ Load Case Success!")
        print(f"Data Shape: {data.shape}") # 应该是 (C, H, W)
        print(f"Lmks Shape: {lmks.shape}") # 应该是 (2, 128, 2)
        print(f"Lmks Range: Y[{lmks[...,0].min():.1f}, {lmks[...,0].max():.1f}], X[{lmks[...,1].min():.1f}, {lmks[...,1].max():.1f}]")
        
        # 验证是否全 0
        if np.max(lmks) == 0:
            print("⚠️ Warning: Loaded landmarks are all zeros. Check if _lmks.npy exists.")
        
    except Exception as e:
        print(f"❌ Dataset Load Failed: {e}")
        return

    # 3. 模拟 DataLoader 裁剪逻辑 (验证坐标对齐)
    print("\n=== Simulating Crop ===")
    # 假设裁剪中心区域 256x256
    H, W = data.shape[1], data.shape[2]
    crop_size = 256
    y_min = (H - crop_size) // 2
    x_min = (W - crop_size) // 2
    
    # 模拟 generate_train_batch 里的减法
    lmks_crop = lmks.copy()
    lmks_crop[..., 0] -= y_min
    lmks_crop[..., 1] -= x_min
    
    # 绘图验证
    img_crop = data[0, y_min:y_min+crop_size, x_min:x_min+crop_size]
    
    plt.figure(figsize=(8, 8))
    plt.imshow(img_crop, cmap='gray')
    
    # 绘制关键点
    # 注意: matplotlib scatter 使用 (x, y)，而我们的 lmks 现在是 (y, x)
    # 所以 scatter 时要传 (lmks_crop[..., 1], lmks_crop[..., 0])
    plt.scatter(lmks_crop[0, :, 1], lmks_crop[0, :, 0], c='red', s=5, label='SVC')
    plt.scatter(lmks_crop[1, :, 1], lmks_crop[1, :, 0], c='cyan', s=5, label='IVC')
    plt.legend()
    plt.title("Cropped Patch with Aligned Landmarks")
    plt.savefig("verify_dataloader_crop.png")
    print("✅ Visualization saved to verify_dataloader_crop.png. Please check it.")

if __name__ == "__main__":
    verify()