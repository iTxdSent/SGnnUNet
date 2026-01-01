from PIL import Image

def get_image_shape_pil(image_path):
    with Image.open(image_path) as img:
        
        # 获取图像的尺寸信息
        width, height = img.size
        # 检查是否有Alpha通道
        channels = len(img.getbands())
        print(f"图像形状:{img} 高度 = {height}, 宽度 = {width}, 通道数 = {channels}")

# 使用函数
image_path = '/data0/users/liuxiangdong/code/nnUNet/nnUNet_predict_results/Dataset120_results_ppp/141.png'  # 替换为你的PNG图片路径
get_image_shape_pil(image_path)