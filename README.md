![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d6fc755c1f2e401f96b19e3fa0642503.png)
大规模红外海上细分类船舶数据集，使用红外摄像头拍摄海上、港口和海边上的邮轮、散货船、军舰、帆船、皮划艇 、集装箱船、渔船共计7类船只目标。8000余张图像，标注voc格式的xml文件方式标注，1GB数据量![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e26d0694722c4062b62ad009b4b686d1.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c284daa786cd4c7197d6e288ecfabeb7.png)
据集介绍
数据集概述
数据集名称：Infrared Maritime Fine-grained Ship Dataset (IMFSD)
数据类型：红外图像
目标类别：邮轮、散货船、军舰、帆船、皮划艇、集装箱船、渔船
图像数量：8000余张
数据量：约1GB
标注格式：VOC格式的XML文件
数据集目录结构
深色版本
IMFSD/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
标注文件格式
每个图像对应一个VOC格式的XML文件，包含目标的类别和边界框信息。例如：

xml
深色版本
<annotation>
    <folder>train</folder>
    <filename>000001.jpg</filename>
    <path>/path/to/IMFSD/images/train/000001.jpg</path>
    <source>
        <database>Unknown</database>
    </source>
    <size>
        <width>640</width>
        <height>480</height>
        <depth>3</depth>
    </size>
    <segmented>0</segmented>
    <object>
        <name>cruise_ship</name>
        <pose>Unspecified</pose>
        <truncated>0</truncated>
        <difficult>0</difficult>
        <bndbox>
            <xmin>100</xmin>
            <ymin>150</ymin>
            <xmax>300</xmax>
            <ymax>400</ymax>
        </bndbox>
    </object>
</annotation>
数据集配置文件
创建一个data.yaml文件，配置数据集的路径和类别信息：

yaml
深色版本
path: ./IMFSD  # 数据集路径
train: images/train  # 训练集图像路径
val: images/val  # 验证集图像路径
test: images/test  # 测试集图像路径

nc: 7  # 类别数
names: ['cruise_ship', 'bulk_carrier', 'military_ship', 'sailboat', 'kayak', 'container_ship', 'fishing_boat']  # 类别名称
YOLOv8训练代码
安装YOLOv8库和依赖项：
bash
深色版本
git clone https://github.com/ultralytics/ultralytics.git
cd ultralytics
pip install -r requirements.txt
转换标注格式：
YOLOv8需要YOLO格式的标注文件，而不是VOC格式。我们可以编写一个脚本来将VOC格式的XML文件转换为YOLO格式的TXT文件。
python
深色版本
import xml.etree.ElementTree as ET
import os

def convert_voc_to_yolo(voc_file, yolo_file, class_names):
    tree = ET.parse(voc_file)
    root = tree.getroot()

    width = int(root.find('size/width').text)
    height = int(root.find('size/height').text)

    with open(yolo_file, 'w') as f:
        for obj in root.findall('object'):
            class_name = obj.find('name').text
            if class_name not in class_names:
                continue
            class_id = class_names.index(class_name)

            bbox = obj.find('bndbox')
            x_min = float(bbox.find('xmin').text)
            y_min = float(bbox.find('ymin').text)
            x_max = float(bbox.find('xmax').text)
            y_max = float(bbox.find('ymax').text)

            x_center = (x_min + x_max) / 2.0 / width
            y_center = (y_min + y_max) / 2.0 / height
            w = (x_max - x_min) / width
            h = (y_max - y_min) / height

            f.write(f"{class_id} {x_center} {y_center} {w} {h}\n")

def convert_all_voc_to_yolo(voc_dir, yolo_dir, class_names):
    os.makedirs(yolo_dir, exist_ok=True)
    for filename in os.listdir(voc_dir):
        if filename.endswith('.xml'):
            voc_file = os.path.join(voc_dir, filename)
            yolo_file = os.path.join(yolo_dir, filename.replace('.xml', '.txt'))
            convert_voc_to_yolo(voc_file, yolo_file, class_names)

if __name__ == "__main__":
    class_names = ['cruise_ship', 'bulk_carrier', 'military_ship', 'sailboat', 'kayak', 'container_ship', 'fishing_boat']
    voc_train_dir = 'IMFSD/labels/train'
    yolo_train_dir = 'IMFSD/labels/train_yolo'
    convert_all_voc_to_yolo(voc_train_dir, yolo_train_dir, class_names)

    voc_val_dir = 'IMFSD/labels/val'
    yolo_val_dir = 'IMFSD/labels/val_yolo'
    convert_all_voc_to_yolo(voc_val_dir, yolo_val_dir, class_names)
训练模型：
python
深色版本
from ultralytics import YOLO

def train_model(data_yaml_path, model_config, epochs, batch_size, img_size):
    # 加载模型
    model = YOLO(model_config)

    # 训练模型
    results = model.train(
        data=data_yaml_path,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size
    )

    # 保存模型
    model.save("runs/train/ship_recognition/best.pt")

if __name__ == "__main__":
    data_yaml_path = 'IMFSD/data.yaml'
    model_config = 'yolov8s.yaml'
    epochs = 100
    batch_size = 16
    img_size = 640

    train_model(data_yaml_path, model_config, epochs, batch_size, img_size)
详细解释
安装YOLOv8和依赖项：
克隆YOLOv8仓库并安装所有必要的依赖项。
转换标注格式：
编写一个脚本来将VOC格式的XML文件转换为YOLO格式的TXT文件。
遍历所有VOC格式的标注文件，提取边界框和类别信息，并将其转换为YOLO格式。
训练模型：
导入YOLOv8库。
加载模型配置文件。
调用model.train方法进行训练。
保存训练后的最佳模型。
运行训练脚本
将上述脚本保存为一个Python文件（例如train_yolov8.py），然后运行它。

bash
深色版本
python train_yolov8.py
输出结果
运行脚本后，YOLOv8会在指定的输出目录中生成训练日志和最佳模型文件。你可以使用这些模型文件进行推理和评估。
