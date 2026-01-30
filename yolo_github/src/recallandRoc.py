import os
from ultralytics import YOLO

# 使用绝对路径确保万无一失
model_path = 'runs/segment/train_testImg_fix/weights/best.pt'
# 2. 图片路径：确保指向包含图片的 testImg 文件夹
hospital_data_path = '../resource/testImg'

def main():
    # 加载本地模型
    try:
        model = YOLO(model_path)
        print(f"成功加载本地权重: {model_path}")
    except Exception as e:
        print(f"模型加载失败，请检查路径: {e}")
        return

    # 获取待测图片
    img_files = [f for f in os.listdir(hospital_data_path) if f.lower().endswith(('.jpg', '.png'))]

    for img_file in img_files:
        full_path = os.path.join(hospital_data_path, img_file)

        # 直接使用 YOLO 进行推理，不再调用需要联网的 SwinTransformer
        results = model.predict(
            source=full_path,
            save=True,
            project='runs/inference',
            name='test_results',
            exist_ok=True
        )
    print("所有图片处理完成，请查看 runs/inference/test_results 文件夹。")


if __name__ == '__main__':
    main()