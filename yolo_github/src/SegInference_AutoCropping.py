import cv2
import os
import torch
from ultralytics import YOLO

# 1. 加载训练好的 YOLOv9 分割模型
weights = 'runs/train/polyp_project/weights/best.pt'
if not os.path.exists(weights):
    weights = 'yolov9c-seg.pt'

yolo_model = YOLO(weights)

"""
    从指定图片中检测并裁剪息肉区域，保存到指定目录

    Args:
    img_path(str): 原始图片的路径
    save_dir(str): 裁剪后图片的保存目录

Returns:
list: 裁剪后图片的路径列表
"""


def get_polyp_crops(img_path, save_dir='../resource/crops/'):
    if not os.path.exists(save_dir): os.makedirs(save_dir)

    # 强制 CPU 推理防止环境报错
    results = yolo_model.predict(source=img_path, conf=0.3, device='cpu')
    img_orig = cv2.imread(img_path)
    crop_paths = []

    if results and len(results[0].boxes) > 0:
        for i, box in enumerate(results[0].boxes.xyxy):
            x1, y1, x2, y2 = map(int, box)
            crop = img_orig[y1:y2, x1:x2]
            path = os.path.join(save_dir, f"{i}_{os.path.basename(img_path)}")
            cv2.imwrite(path, crop)
            crop_paths.append(path)

    # 统一返回值格式：[路径列表], [掩码数据]
    return crop_paths, results[0].masks