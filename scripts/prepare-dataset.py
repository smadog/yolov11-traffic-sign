import os
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path


def setup_directories():
    """设置目录路径 - 使用绝对路径"""
    source_dir = Path(r"D:\xly\project\pycharm project\yolov11\yolov11-traffic-sign\dataset")
    image_source_dir = source_dir / "images"
    annot_source_dir = source_dir / "annotations"
    output_dir = Path(r"D:\xly\project\pycharm project\yolov11\yolov11-traffic-sign\formatted_dataset")
    return source_dir, image_source_dir, annot_source_dir, output_dir


def get_class_names_from_annotations(annot_dir):
    """从标注文件中自动提取所有类别名称"""
    class_names = set()
    # 检查标注目录是否存在文件
    if not annot_dir.exists():
        print(f"错误: 标注目录不存在 {annot_dir}")
        return []

    xml_files = list(annot_dir.glob("*.xml"))
    print(f"找到 {len(xml_files)} 个XML标注文件")

    for xml_file in xml_files[:10]:  # 只检查前10个文件以加快速度
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
            for obj in root.findall('object'):
                class_name = obj.find('name').text
                class_names.add(class_name)
        except Exception as e:
            print(f"解析 {xml_file} 时出错: {e}")
            continue

    return sorted(list(class_names))


def convert_voc_to_yolo(xml_path, class_name_to_id):
    """将单个VOC XML文件转换为YOLO格式"""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()

        size = root.find('size')
        img_width = int(size.find('width').text)
        img_height = int(size.find('height').text)

        yolo_lines = []

        for obj in root.findall('object'):
            class_name = obj.find('name').text
            if class_name not in class_name_to_id:
                continue

            class_id = class_name_to_id[class_name]
            bndbox = obj.find('bndbox')
            xmin = float(bndbox.find('xmin').text)
            ymin = float(bndbox.find('ymin').text)
            xmax = float(bndbox.find('xmax').text)
            ymax = float(bndbox.find('ymax').text)

            center_x = (xmin + xmax) / 2 / img_width
            center_y = (ymin + ymax) / 2 / img_height
            width = (xmax - xmin) / img_width
            height = (ymax - ymin) / img_height

            yolo_lines.append(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}")

        return yolo_lines
    except Exception as e:
        print(f"转换文件 {xml_path} 时出错: {e}")
        return []


def process_single_file(xml_file, image_source_dir, output_split_dir, class_name_to_id):
    """处理单个XML文件"""
    stem = xml_file.stem

    # 查找对应的图片文件
    img_file = None
    for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG']:
        potential_file = image_source_dir / (stem + ext)
        if potential_file.exists():
            img_file = potential_file
            break

    if not img_file:
        print(f"警告: 未找到 {stem} 的图片文件")
        return False

    # 转换XML到YOLO格式
    yolo_lines = convert_voc_to_yolo(xml_file, class_name_to_id)
    if not yolo_lines:
        print(f"警告: {stem} 没有有效的标注")
        return False

    # 创建输出目录
    images_output_dir = output_split_dir / "images"
    labels_output_dir = output_split_dir / "labels"
    images_output_dir.mkdir(parents=True, exist_ok=True)
    labels_output_dir.mkdir(parents=True, exist_ok=True)

    # 复制图片文件
    img_dest = images_output_dir / img_file.name
    shutil.copy2(img_file, img_dest)

    # 保存YOLO格式标注
    label_dest = labels_output_dir / f"{stem}.txt"
    with open(label_dest, 'w', encoding='utf-8') as f:
        f.write('\n'.join(yolo_lines))

    print(f"已处理: {stem}")
    return True


def create_data_yaml(output_dir, class_names):
    """创建YOLO数据集配置文件"""
    yaml_content = f"""path: {output_dir}
train: train/images
val: val/images

nc: {len(class_names)}
names: {class_names}
"""

    yaml_file = output_dir / "data.yaml"
    with open(yaml_file, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    print(f"配置文件已创建: {yaml_file}")


def main():
    """主函数"""
    print("开始转换数据集格式...")

    # 设置目录
    source_dir, image_source_dir, annot_source_dir, output_dir = setup_directories()

    # 检查目录是否存在
    print(f"源图片目录: {image_source_dir}")
    print(f"源标注目录: {annot_source_dir}")
    print(f"输出目录: {output_dir}")

    if not image_source_dir.exists():
        print(f"错误: 图片目录不存在 {image_source_dir}")
        return

    if not annot_source_dir.exists():
        print(f"错误: 标注目录不存在 {annot_source_dir}")
        return

    # 自动检测类别名称
    class_names = get_class_names_from_annotations(annot_source_dir)
    if not class_names:
        class_names = ["crack", "pothole", "flooded", "blockage"]

    class_name_to_id = {name: idx for idx, name in enumerate(class_names)}
    print(f"检测到类别: {class_names}")

    # 创建输出目录
    (output_dir / "train" / "images").mkdir(parents=True, exist_ok=True)
    (output_dir / "train" / "labels").mkdir(parents=True, exist_ok=True)
    (output_dir / "val" / "images").mkdir(parents=True, exist_ok=True)
    (output_dir / "val" / "labels").mkdir(parents=True, exist_ok=True)

    # 获取所有XML文件
    xml_files = list(annot_source_dir.glob("*.xml"))
    print(f"找到 {len(xml_files)} 个XML文件")
    random.shuffle(xml_files)

    # 划分训练集和验证集
    split_idx = int(len(xml_files) * 0.8)
    train_files = xml_files[:split_idx]
    val_files = xml_files[split_idx:]

    print(f"数据集划分: {len(train_files)} 训练, {len(val_files)} 验证")

    # 处理训练集
    train_count = 0
    print("正在处理训练集...")
    for xml_file in train_files:
        if process_single_file(xml_file, image_source_dir, output_dir / "train", class_name_to_id):
            train_count += 1

    # 处理验证集
    val_count = 0
    print("正在处理验证集...")
    for xml_file in val_files:
        if process_single_file(xml_file, image_source_dir, output_dir / "val", class_name_to_id):
            val_count += 1

    # 创建配置文件
    create_data_yaml(output_dir, class_names)

    print(f"转换完成: {train_count} 训练样本, {val_count} 验证样本")


if __name__ == "__main__":
    main()