from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
import numpy as np
import os
import tkinter as tk
from tkinter import filedialog

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# ---------- 1. 文件选择 ----------
root = tk.Tk()
root.withdraw()                          # 不显示主窗口
image_path = filedialog.askopenfilename(
    title='选择待检测图片',
    filetypes=[('Image Files', '*.jpg *.jpeg *.png *.bmp')]
)
if not image_path:                       # 用户点了“取消”
    print('未选择文件，程序退出。')
    exit()

# ---------- 2. 加载模型 ----------
model = YOLO(r"D:\xly\project\pycharm project\yolov11\yolov11-traffic-sign\first_training\weights\best.pt")

# ---------- 3. 预测图片 ----------
results = model(image_path)
image = cv2.imread(image_path)

def plot_detection_results(image, results):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(12, 8))
    for result in results:
        boxes = result.boxes
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            plt.imshow(image_rgb)
            for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, cls_ids):
                x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                class_name = result.names[cls_id]
                plt.gca().add_patch(plt.Rectangle((x1, y1), x2-x1, y2-y1,
                                                  fill=False, edgecolor='red', lw=2))
                plt.text(x1, y1-10, f'{class_name}:{conf:.2f}',
                         bbox=dict(facecolor='red', alpha=0.5),
                         fontsize=10, color='white')
            plt.axis('off')
            plt.title(f'检测结果 - 共检测到 {len(boxes)} 个目标', fontsize=14)
    return plt

plt = plot_detection_results(image, results)
plt.tight_layout()
plt.show()