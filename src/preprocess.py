import torch
from PIL import Image, ImageOps, ImageFilter
from torchvision import transforms
import torchvision.transforms.functional as TF

def get_center_of_mass(image):

    # 检查输入形状
    if image.shape != (1, 28, 28):
        raise ValueError(f"输入形状错误：{image.shape}")

    image = image.squeeze(0)

    # 计算总灰度
    total_mass = image.sum()

    if total_mass.item() == 0:
        raise ValueError("图片为空白，请先书写数字")

    # 创建坐标
    x = torch.arange(28, dtype=torch.float32, device=image.device)
    y = torch.arange(28, dtype=torch.float32, device=image.device)

    # 分别计算每列、每行的灰度总和
    col_sum = image.sum(dim=0)
    row_sum = image.sum(dim=1)

    # 根据质心公式计算
    center_x = (x * col_sum).sum() / total_mass
    center_y = (y * row_sum).sum() / total_mass

    return center_x.item(), center_y.item()

def center_image(image, target=14.0):

    # 获取当前灰度重心
    center_x, center_y = get_center_of_mass(image)

    # 计算平移距离
    dx = round(target - center_x)
    dy = round(target - center_y)

    # 平移图片
    centered_image = TF.affine(
        image,
        angle=0,
        translate=[dx, dy],
        scale=1.0,
        shear=0,
        fill=0
    )

    return centered_image



def preprocess_image(image):

    # 1. 灰度化
    gray_image = image.convert("L")

    # 2. 黑白反色
    inverted_image = ImageOps.invert(gray_image)

    # 3. 检测空白图片
    mask = inverted_image.point(
        lambda x: 255 if x > 50 else 0
    )

    bbox = mask.getbbox()

    if bbox is None:
        raise ValueError("未检测到手写笔迹")

    # 4. 裁剪笔迹
    cropped_image = inverted_image.crop(bbox)

    # 5. 笔迹加粗
    radius = max(1, round(max(cropped_image.size) * 0.05))

    padded_image = ImageOps.expand(
        cropped_image,
        border=radius,
        fill=0
    )

    thickened_image = padded_image.filter(
        ImageFilter.MaxFilter(2 * radius + 1)
    )

    # 6. 等比例缩放
    width, height = thickened_image.size

    scale = 20 / max(width, height)

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    resized_image = thickened_image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # 7. 填充至28×28
    canvas = Image.new("L", (28, 28), color=0)

    left = (28 - new_width) // 2
    top = (28 - new_height) // 2

    canvas.paste(resized_image, (left, top))

    # 8. 转换为Tensor
    image_tensor = transforms.ToTensor()(canvas)

    # 9. 灰度重心居中
    final_image = center_image(image_tensor)

    return final_image