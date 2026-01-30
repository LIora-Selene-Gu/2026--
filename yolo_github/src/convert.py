import cv2
import os

# 修改这里：放你下载好的 Kaggle 黑白图路径
mask_dir = '../resource/images'
# 修改这里：放你准备好的标签文件夹路径
label_dir = '../resource/labels'

if not os.path.exists(label_dir): os.makedirs(label_dir)

for mask_name in os.listdir(mask_dir):
    mask = cv2.imread(os.path.join(mask_dir, mask_name), 0)
    # 找轮廓：把黑白边界变成坐标点
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    with open(os.path.join(label_dir, mask_name.replace('.jpg', '.txt').replace('.png', '.txt')), 'w') as f:
        for cnt in contours:
            # 简化一下坐标，别让文件太大`
            poly = cnt.reshape(-1).tolist()
            # 归一化：把像素坐标变成 0 到 1 之间的小数
            h, w = mask.shape
            line = "0 " + " ".join([str(val / w if i % 2 == 0 else val / h) for i, val in enumerate(poly)])
            f.write(line + "\n")
print("转换完成！你可以去 labels 文件夹看看是不是多了一堆 .txt 文件。")