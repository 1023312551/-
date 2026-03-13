import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import numpy as np

# 1. 定义数据转换
# 训练集：可以加入数据增强
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),  # 统一图片大小
    transforms.RandomHorizontalFlip(p=0.5),  # 随机水平翻转
    transforms.RandomRotation(10),  # 随机旋转±10度
    transforms.ColorJitter(brightness=0.2, contrast=0.2),  # 颜色调整
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],  # ImageNet的标准化参数
                         std=[0.229, 0.224, 0.225])
])

# 验证/测试集：只做必要转换，不做数据增强
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# 2. 使用ImageFolder加载整个数据集
print("正在加载数据集...")
full_dataset = torchvision.datasets.ImageFolder(
    root='E:/数据集',  # 指向包含4个文件夹的父目录
    transform=train_transform  # 先用训练集的transform，后面会分开处理
)

# 3. 查看数据集信息
print(f"\n数据集信息:")
print(f"总图片数: {len(full_dataset)}")
print(f"类别: {full_dataset.classes}")
print(f"类别到索引: {full_dataset.class_to_idx}")

# 统计每个类别的图片数量
from collections import Counter

indices = [full_dataset.targets[i] for i in range(len(full_dataset))]
class_counts = Counter(indices)
print("\n各类别图片数量:")
for class_name, class_idx in full_dataset.class_to_idx.items():
    print(f"  {class_name}: {class_counts[class_idx]}张")

# 4. 划分训练集和验证集（80%训练，20%验证）
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = random_split(
    full_dataset, [train_size, val_size]
)

# 5. 为训练集和验证集设置不同的transform
# 因为random_split返回的是Subset，需要重新设置transform
train_dataset.dataset.transform = train_transform
val_dataset.dataset.transform = val_transform

# 6. 创建数据加载器
batch_size = 32
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0,  # Windows系统用0
    pin_memory=True if torch.cuda.is_available() else False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0,
    pin_memory=True if torch.cuda.is_available() else False
)

print(f"\n数据加载器创建完成:")
print(f"训练集批次数量: {len(train_loader)}")
print(f"验证集批次数量: {len(val_loader)}")


# 7. 可视化一些图片（检查数据是否正确）
def imshow(img, title=None):
    """显示图片"""
    img = img.numpy().transpose((1, 2, 0))
    # 反标准化
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = std * img + mean
    img = np.clip(img, 0, 1)
    plt.imshow(img)
    if title:
        plt.title(title)
    plt.axis('off')


# 获取一个batch的数据
dataiter = iter(train_loader)
images, labels = next(dataiter)

# 显示前8张图片
plt.figure(figsize=(12, 6))
for i in range(8):
    plt.subplot(2, 4, i + 1)
    imshow(images[i], full_dataset.classes[labels[i]])
plt.tight_layout()
plt.show()

# 8. 简单的模型训练示例
import torch.nn as nn
import torch.optim as optim
from torchvision import models

# 检查GPU
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 加载预训练模型
model = models.resnet18(pretrained=True)

# 修改最后一层，适配类别数（4类）
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 4)
model = model.to(device)

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 简单的训练循环
num_epochs = 5
print("\n开始训练...")

for epoch in range(num_epochs):
    # 训练阶段
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for i, (inputs, labels) in enumerate(train_loader):
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        if i % 10 == 9:  # 每10个批次打印一次
            print(f'Epoch {epoch + 1}, Batch {i + 1}, Loss: {running_loss / 10:.3f}, Acc: {100 * correct / total:.2f}%')
            running_loss = 0.0

    # 验证阶段
    model.eval()
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    print(f'Epoch {epoch + 1} 验证准确率: {100 * val_correct / val_total:.2f}%')

print("训练完成！")

# 9. 保存模型
torch.save(model.state_dict(), 'citrus_classifier.pth')
print("模型已保存为 citrus_classifier.pth")
