import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import torch
import torch.nn as nn
from torchvision import models, transforms
import numpy as np
import os

# ==================== 配置 ====================
MODEL_PATH = 'citrus_classifier.pth'          # 模型文件路径
CLASS_NAMES = ['健康叶子', '健康柑橘', '黄龙病叶子', '黄龙病柑橘']
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ==================== 加载模型 ====================
def load_model(model_path):
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(512, 4)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    return model

try:
    model = load_model(MODEL_PATH)
    print("模型加载成功！")
except Exception as e:
    model = None
    print(f"模型加载失败：{e}")

# ==================== 图片预处理 ====================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ==================== GUI 界面 ====================
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("柑橘病害识别系统")
        self.root.geometry("700x600")

        # 设置中文字体（Windows 常见中文字体）
        self.font_title = ('Microsoft YaHei', 16, 'bold')
        self.font_text = ('Microsoft YaHei', 12)
        self.font_result = ('Microsoft YaHei', 14, 'bold')

        # 标题
        tk.Label(root, text="柑橘病害智能识别", font=self.font_title).pack(pady=10)

        # 选择图片按钮
        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=5)
        tk.Button(btn_frame, text="选择图片", command=self.load_image, font=self.font_text,
                  bg='#4CAF50', fg='white', padx=20, pady=5).pack(side=tk.LEFT, padx=10)
        tk.Button(btn_frame, text="退出", command=root.quit, font=self.font_text,
                  bg='#f44336', fg='white', padx=20, pady=5).pack(side=tk.LEFT, padx=10)

        # 图片显示区域
        self.image_label = tk.Label(root, bg='gray', width=400, height=300)
        self.image_label.pack(pady=10, expand=True)

        # 预测结果标签
        self.result_var = tk.StringVar()
        self.result_var.set("请选择一张图片进行识别")
        tk.Label(root, textvariable=self.result_var, font=self.font_result, fg='blue').pack(pady=5)

        # 概率显示区域（使用画布绘制条形图）
        self.canvas_frame = tk.Frame(root)
        self.canvas_frame.pack(pady=10, fill=tk.X, padx=20)

        self.canvases = []
        self.prob_labels = []
        for i, name in enumerate(CLASS_NAMES):
            frame = tk.Frame(self.canvas_frame)
            frame.pack(fill=tk.X, pady=2)

            # 类别名称标签
            lbl = tk.Label(frame, text=name, font=self.font_text, width=12, anchor='w')
            lbl.pack(side=tk.LEFT)

            # 概率值标签
            prob_lbl = tk.Label(frame, text="0.00%", font=self.font_text, width=8, anchor='e')
            prob_lbl.pack(side=tk.RIGHT)

            # 条形图画布
            canvas = tk.Canvas(frame, height=20, bg='lightgray')
            canvas.pack(fill=tk.X, padx=(5,0), expand=True)

            self.canvases.append(canvas)
            self.prob_labels.append(prob_lbl)

        # 底部状态栏
        self.status = tk.Label(root, text="就绪", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

    def load_image(self):
        if model is None:
            messagebox.showerror("错误", "模型未加载成功，请检查模型文件！")
            return

        file_path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not file_path:
            return

        try:
            # 显示图片
            img = Image.open(file_path)
            img.thumbnail((400, 300))
            self.tk_img = ImageTk.PhotoImage(img)
            self.image_label.config(image=self.tk_img)

            # 进行预测
            self.predict(file_path)

        except Exception as e:
            messagebox.showerror("错误", f"无法加载图片：{e}")

    def predict(self, image_path):
        try:
            # 预处理
            img = Image.open(image_path).convert('RGB')
            input_tensor = transform(img).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                outputs = model(input_tensor)
                probs = torch.nn.functional.softmax(outputs[0], dim=0).cpu().numpy()

            # 更新结果标签
            pred_idx = np.argmax(probs)
            pred_name = CLASS_NAMES[pred_idx]
            confidence = probs[pred_idx] * 100
            self.result_var.set(f"识别结果：{pred_name}  置信度：{confidence:.2f}%")

            # 更新概率条形图
            max_width = 400  # 条形图最大宽度
            for i, (canvas, prob_lbl) in enumerate(zip(self.canvases, self.prob_labels)):
                prob = probs[i] * 100
                prob_lbl.config(text=f"{prob:.2f}%")
                canvas.delete("bar")
                bar_width = int(max_width * probs[i])
                canvas.create_rectangle(0, 0, bar_width, 20, fill='#2196F3', tags="bar")
                # 添加边框
                canvas.create_rectangle(0, 0, max_width, 20, outline='black', tags="bar")

            self.status.config(text=f"已识别：{os.path.basename(image_path)}")

        except Exception as e:
            messagebox.showerror("预测错误", str(e))

if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
