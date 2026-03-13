import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

# 配置
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model_path = 'citrus_classifier.pth'  # 刚保存的模型
class_names = ['健康叶子', '健康柑橘', '黄龙病叶子', '黄龙病柑橘']  # 注意顺序与训练一致

# 加载模型
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(512, 4)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# 预处理（必须与训练时的验证集预处理一致）
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def predict_image(image_path):
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.nn.functional.softmax(outputs[0], dim=0)

    # 显示结果
    print(f"\n图片: {image_path}")
    for i, name in enumerate(class_names):
        print(f"{name:10s}: {probs[i].item()*100:6.2f}%")
    pred_idx = torch.argmax(probs).item()
    print(f"预测结果: {class_names[pred_idx]} (置信度: {probs[pred_idx].item()*100:.2f}%)")
    return probs

# 测试
test_images = [
    "E:/数据集/健康柑橘/fresca-1-_png.rf.3b6ac4b06d1b5de8cd828d0cac25568e.jpg",   # ，需要自主替换
    "E:/数据集/黄龙病柑橘/3-HLB-2-1.jpg", # 需要自主替换
    "E:/数据集/健康叶子/brightened_IMG_20230630_192958.jpg",   # ，需要自主替换
    "E:/数据集/黄龙病叶子/3-HLB-1-6.jpg"  # 需要自主替换
]

for img_path in test_images:
    try:
        predict_image(img_path)
    except FileNotFoundError:
        print(f"文件不存在: {img_path}")