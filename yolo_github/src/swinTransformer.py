import timm
import torch
from torchvision import transforms
from PIL import Image
import os

# 设备配置（优先GPU，无GPU则用CPU）
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 2. 加载Swin-Transformer (Tiny版)，修正num_classes参数
# 类别定义：0: 息肉, 1: 炎症/充血, 2: 其他
class_names = ['息肉', '炎症/充血', '其他']
swin_model = timm.create_model(
    'swin_tiny_patch4_window7_224',
    pretrained=True,
    num_classes=len(class_names)  # 自动匹配类别数，避免硬编码错误
)
swin_model = swin_model.to(device)  # 模型移至指定设备
swin_model.eval()

# 医疗影像标准化预处理（与模型训练一致）
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


def classify_polyp(crop_path):
    """
    对息肉裁剪图进行分类推理
    Args:
        crop_path (str): 裁剪后的息肉图片路径
    Returns:
        tuple: (类别名称, 置信度分数)，失败返回(None, 0.0)
    """
    # 异常处理：检查路径是否存在
    if not os.path.exists(crop_path):
        print(f"错误：图片路径 {crop_path} 不存在！")
        return None, 0.0

    try:
        # 读取并转换为RGB图像
        img = Image.open(crop_path).convert('RGB')
        # 预处理+增加batch维度+移至指定设备
        input_tensor = preprocess(img).unsqueeze(0).to(device)

        # 推理（禁用梯度计算）
        with torch.no_grad():
            output = swin_model(input_tensor)
            probabilities = torch.softmax(output, dim=1)
            score, pred = torch.max(probabilities, 1)

        # 返回类别名称和置信度（保留4位小数）
        pred_class = class_names[pred.item()]
        pred_score = round(score.item(), 4)
        return pred_class, pred_score

    except Exception as e:
        print(f"错误：处理图片 {crop_path} 失败，原因：{str(e)}")
        return None, 0.0


# 测试示例
if __name__ == "__main__":
    test_crop_path = "crops/test_polyp_crop_0.jpg"  # 替换为你的裁剪图路径
    class_result, score_result = classify_polyp(test_crop_path)
    if class_result:
        print(f"分类结果：{class_result}，置信度：{score_result}")