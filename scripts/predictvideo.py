from ultralytics import YOLO  # 导入YOLO模型类
import cv2  # 导入OpenCV库，用于视频处理


def process_video():
    """主函数：处理视频文件并进行目标检测"""

    # 1. 加载训练好的模型
    model = YOLO(r"D:\xly\project\pycharm project\yolov11\yolov11-traffic-sign\first_training\weights\best.pt")

    # 2. 打开输入视频文件
    video_path = r"D:\xly\project\pycharm project\yolov11\yolov11-traffic-sign\testvideo.mp4"
    cap = cv2.VideoCapture(video_path)

    # 3. 获取视频属性
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 4. 创建输出视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('output_video.mp4', fourcc, fps, (width, height))

    # 5. 逐帧处理循环
    frame_count = 0
    while True:
        # 读取下一帧
        ret, frame = cap.read()
        if not ret:
            break

        # 6. 使用YOLO进行目标检测
        results = model(frame, verbose=False)

        # 7. 在帧上绘制检测结果
        annotated_frame = results[0].plot()

        # 8. 将处理后的帧写入输出视频
        out.write(annotated_frame)

        # 9. 进度显示
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"已处理 {frame_count} 帧")

    # 10. 释放资源
    cap.release()
    out.release()
    print("视频处理完成！")


if __name__ == "__main__":
    process_video()