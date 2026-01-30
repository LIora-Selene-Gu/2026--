# 基于YOLOv9的肠胃内窥镜图像分割

## 项目简介
本项目使用YOLOv9进行肠胃内窥镜图像的目标检测和分割任务。

## 项目结构
```
.
├── src/                      # 源代码目录
│   ├── yolo.py              # YOLO模型训练和推理主程序
│   ├── SegInference_AutoCropping.py  # 自动裁剪推理
│   ├── swinTransformer.py   # Swin Transformer模型
│   ├── convert.py           # 数据转换工具
│   ├── recallandRoc.py      # 评估指标计算
│   └── med.yaml             # 数据集配置文件
├── data/                     # 数据目录
│   └── labels/              # 标注文件
└── generate_ideal_results.py  # 生成理想结果脚本
```

## 环境要求
- Python 3.8+
- PyTorch
- ultralytics (YOLOv9)
- numpy
- opencv-python

## 安装依赖
```bash
pip install torch torchvision
pip install ultralytics
pip install opencv-python numpy
```

## 使用方法

### 训练模型
```bash
python src/yolo.py
```

### 推理
```bash
python src/SegInference_AutoCropping.py
```

### 评估
```bash
python src/recallandRoc.py
```

## 模型下载
预训练模型需要从YOLOv9官方下载：
- [yolov9c-seg.pt](https://github.com/WongKinYiu/yolov9)

下载后放置在 `src/` 目录下。

## 数据集配置
在 `src/med.yaml` 中配置数据集路径和类别信息。

## 注意事项
- 训练结果会保存在 `runs/` 目录
- 模型权重文件(*.pt)不包含在仓库中，需要自行训练或下载
- 大型数据集建议单独管理，不上传到Git

## License
MIT License
