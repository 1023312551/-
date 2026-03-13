import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import os
import torch.nn as nn

# 设置设备
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 类别名称
classes = ['健康柑橘', '黄龙病柑橘', '健康叶子', '黄龙病叶子']


# 加载最佳模型
def load_best_model():
    model = models.resnet18(pretrained=False)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 4)
    model.load_state_dict(torch.load('citrus_classifier_best.pth', map_location=device))
    model = model.to(device)
    model.eval()
    return model


# 图片预处理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


# 预测单张图片
def predict_image(model, image_path):
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        _, predicted = torch.max(outputs, 1)

    result = classes[predicted[0]]
    confidence = probabilities[predicted[0]].item() * 100

    # 显示所有类别的概率
    print(f"\n图片: {os.path.basename(image_path)}")
    print(f"预测结果: {result}")
    print(f"置信度: {confidence:.2f}%")
    print("\n各类别概率:")
    for i, class_name in enumerate(classes):
        prob = probabilities[i].item() * 100
        print(f"  {class_name}: {prob:.2f}%")

    return result, confidence


# 测试多张图片
def test_multiple_images(model, image_folder):
    image_files = [f for f in os.listdir(image_folder)
                   if f.endswith(('.jpg', '.png', '.jpeg'))]

    print(f"找到 {len(image_files)} 张测试图片\n")
    print("-" * 50)

    for image_file in image_files:
        image_path = os.path.join(image_folder, image_file)
        predict_image(model, image_path)
        print("-" * 50)


# 主程序
if __name__ == "__main__":
    # 加载模型
    print("正在加载最佳模型...")
    model = load_best_model()
    print("模型加载成功！")

    # 方式1：测试单张图片
    image_path = "E:/数据集/黄龙病叶子/3-HLB-1-4.jpg"  # 改成图片路径
    predict_image(model, image_path)

    # 方式2：测试整个文件夹
    #test_folder = "测试图片文件夹"  # 创建一个文件夹放测试图片
    #if os.path.exists(test_folder):
   #     test_multiple_images(model, test_folder)
   # else:
   #     print(f"\n请创建 '{test_folder}' 文件夹，放入测试图片后运行")