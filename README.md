# Luckfox Pico Pro Max 人脸考勤与在岗检测 Demo

本项目基于 Luckfox Pico / RV1106 平台实现一个嵌入式视觉考勤应用。程序使用 RKNN 在 NPU 上运行 RetinaFace、MobileFaceNet 和 YOLOv5n 模型，完成摄像头采集、人脸识别打卡、门禁权限判断、在岗检测、LCD 显示和 UART 串口上报。

当前仓库的主应用是 `retinaface_facenet_spidev`，默认面向 `LUCKFOX_PICO_PRO_MAX` 和 1.8 寸 SPI TFT 屏幕。

## 功能概览

- 摄像头实时采集画面。
- RetinaFace 检测人脸，MobileFaceNet 提取 128 维人脸特征。
- 通过 `face_db.txt` 加载人员库，支持一人多张样本图并求均值特征。
- 连续多帧确认后触发考勤，降低单帧误识别。
- 记录考勤 CSV 日志，默认路径为 `logs/attendance.csv`。
- 根据人员权限字段输出门禁判断结果。
- 打卡成功后释放人脸模型，切换到 YOLOv5n person 模型进行在岗检测。
- UART4 上报考勤和在岗状态。
- UART2 接收 `WAKE` 命令，从在岗检测切回人脸考勤。
- 1.8 寸 TFT LCD 实时显示状态、识别结果、FPS 和时间。

## 项目构成

```text
Fcdc_Luckfox_demo/
├── README_CN.md                         # 中文说明文档
├── build.sh                             # 默认编译脚本
├── run_retinaface_facenet_spidev.sh      # 板端运行脚本
├── CMakeLists.txt                       # 顶层 CMake 构建配置
├── example/
│   ├── face_db.txt                      # 人脸库配置模板
│   └── retinaface_facenet_spidev/
│       ├── include/
│       │   ├── retinaface_facenet.h      # 人脸检测、特征、考勤接口
│       │   ├── yolov5.h                  # YOLOv5 person 检测接口
│       │   └── postprocess.h             # YOLOv5 后处理接口
│       ├── model/
│       │   ├── RetinaFace.rknn           # 人脸检测模型
│       │   ├── mobilefacenet.rknn        # 人脸特征模型
│       │   └── yolov5n.rknn              # 在岗检测模型
│       └── src/
│           ├── main.cc                   # 主流程、LCD、UART、状态机
│           ├── retinaface.cc             # RetinaFace RKNN 推理
│           ├── facenet.cc                # FaceNet 特征、人员库、考勤日志
│           ├── yolov5.cc                 # YOLOv5 RKNN 推理
│           ├── postprocess.cc            # YOLOv5 后处理
│           └── uart4_receiver_example.c  # UART4 接收端示例
├── lib/
│   ├── Config/ GPIO/ GUI/ LCD/ SPI/      # LCD、SPI、GPIO 驱动封装
│   └── uclibc/                           # RKNN Runtime 与依赖库
├── include/
│   ├── rknn/                             # Rockchip RKNN API 头文件
│   └── opencv2/                          # OpenCV-Mobile 头文件
├── utils/                                # 图像、文件、绘制工具
├── 3rdparty/                             # 第三方依赖
├── scripts/luckfox_onnx_to_rknn/          # ONNX 转 RKNN 脚本说明
└── doc/                                  # RKNN SDK 文档
```

## 使用到的技术栈

- 硬件平台：Luckfox Pico Pro Max，Rockchip RV1106 / RV1103。
- 操作系统与工具链：Linux，CMake，Make，Luckfox Pico SDK uClibc 交叉编译工具链。
- 主要语言：C++，少量 C。
- AI 推理：Rockchip RKNN Runtime，RKNPU NPU 零拷贝输入/输出内存。
- 视觉模型：RetinaFace，MobileFaceNet，YOLOv5n person。
- 图像处理：OpenCV-Mobile，letterbox 缩放，坐标反变换，人脸对齐。
- 外设通信：V4L2 摄像头采集，SPI TFT LCD，sysfs GPIO，UART2/UART4，termios。
- 数据与协议：CSV 考勤日志，文本格式人员库，UART key-value 文本协议。

## 编译

默认脚本已经固定为：

- libc：`uclibc`
- 例程：`retinaface_facenet_spidev`
- 设备：`LUCKFOX_PICO_PRO_MAX`
- SDK 路径：`/home/hkh/luckfox/luckfox-pico`

在项目根目录执行：

```bash
cd /home/hkh/luckfox/Fcdc_Luckfox_demo
chmod a+x ./build.sh
./build.sh
```

清理构建产物：

```bash
./build.sh clean
```

编译完成后会生成：

```text
install/uclibc/retinaface_facenet_spidev_pro_max_demo/
├── retinaface_facenet_spidev
└── model/
    ├── RetinaFace.rknn
    ├── mobilefacenet.rknn
    └── yolov5n.rknn
```

如果 SDK 路径不同，先修改 `build.sh` 中的 `LUCKFOX_SDK_PATH`。

## 人脸库配置

人员库文件为 `face_db.txt`，每行一个人员：

```text
<name> <worker_id> <permission> <img_or_dir_1> [img_or_dir_2 ...]
```

字段说明：

- `name`：人员姓名或标识。
- `worker_id`：工号。
- `permission`：门禁权限，`0` 表示无权限，`1` 表示有权限。
- `img_or_dir`：人员图片文件或图片目录，支持 `jpg/jpeg/png`。

示例：

```text
hkh      1001 1 faces/hkh
zhangsan 1002 1 faces/zhangsan
lisi     1003 0 faces/lisi
```

建议一人一个目录，每人放多张清晰正脸图。程序会扫描目录当前层级下的图片，不递归扫描更深层目录。

## 部署与运行

将编译生成的部署目录上传到开发板，例如放到 `/opt/retinaface_facenet_demo`：

```bash
scp -r install/uclibc/retinaface_facenet_spidev_pro_max_demo root@<board-ip>:/opt/retinaface_facenet_demo
scp example/face_db.txt root@<board-ip>:/opt/retinaface_facenet_demo/face_db.txt
scp -r faces root@<board-ip>:/opt/retinaface_facenet_demo/faces
```

板端运行：

```bash
cd /opt/retinaface_facenet_demo
chmod a+x retinaface_facenet_spidev
mkdir -p logs
RkLunch-stop.sh
./retinaface_facenet_spidev \
  ./model/RetinaFace.rknn \
  ./model/mobilefacenet.rknn \
  ./face_db.txt \
  ./logs/attendance.csv \
  ./model/yolov5n.rknn
```

也可以使用仓库中的启动脚本：

```bash
chmod a+x ./run_retinaface_facenet_spidev.sh
./run_retinaface_facenet_spidev.sh
```

## 运行参数

```bash
./retinaface_facenet_spidev <retina.rknn> <facenet.rknn> <face_db.txt> [attendance.csv] [yolov5n.rknn]
```

参数说明：

- `retina.rknn`：RetinaFace 人脸检测模型。
- `facenet.rknn`：MobileFaceNet 人脸特征模型。
- `face_db.txt`：人员库配置。
- `attendance.csv`：考勤日志输出路径，可省略，默认 `./logs/attendance.csv`。
- `yolov5n.rknn`：YOLOv5n 在岗检测模型，可省略，默认 `./model/yolov5n.rknn`。

## 环境变量

程序支持以下环境变量：

```bash
export ATTENDANCE_UART_WAKE_DEV=/dev/ttyS2
export ATTENDANCE_UART_UPLOAD_DEV=/dev/ttyS4
export ATTENDANCE_YOLO_MODEL=./model/yolov5n.rknn
export ATTENDANCE_TIMEZONE=CST-8
```

说明：

- `ATTENDANCE_UART_WAKE_DEV`：唤醒输入串口，默认 `/dev/ttyS2`。
- `ATTENDANCE_UART_UPLOAD_DEV`：状态上报串口，默认 `/dev/ttyS4`。
- `ATTENDANCE_YOLO_MODEL`：默认 YOLOv5n 模型路径。
- `ATTENDANCE_TIMEZONE`：时间格式化时区，默认 `CST-8`，即中国标准时间。

## 串口协议

UART 配置：

```text
115200 baud, 8N1, no flow control
```

UART4 上报考勤：

```text
ATTEND|name=<name>|worker_id=<id>|perm=<0/1>|dist=<distance>|time=<YYYY-mm-dd HH:MM:SS>
```

UART4 上报在岗状态：

```text
DUTY|on_duty=<0/1>|on_duty_sec=<seconds>|total_sec=<seconds>|score=<confidence>|time=<YYYY-mm-dd HH:MM:SS>
```

UART2 唤醒命令支持：

```text
WAKE
WAKE:CHECKIN
CMD|ACTION=WAKE
```

接线参考：

```text
RV1106 UART4_TX -> 接收端 UART_RX
RV1106 GND      -> 接收端 GND
```

接收端示例在：

```text
example/retinaface_facenet_spidev/src/uart4_receiver_example.c
```

编译接收端示例：

```bash
gcc uart4_receiver_example.c -o uart4_receiver_example
./uart4_receiver_example /dev/ttyS4
```

## 运行流程

1. 程序启动后加载 RetinaFace 和 MobileFaceNet。
2. 读取 `face_db.txt`，为每个人提取或合并样本特征。
3. 摄像头采集画面，LCD 显示检测状态。
4. 检测到已知人员并连续多帧确认后写入考勤日志。
5. 通过 UART4 发送 `ATTEND` 考勤消息。
6. 释放人脸模型，加载 YOLOv5n，进入在岗检测。
7. 定时或状态变化时通过 UART4 发送 `DUTY` 消息。
8. 收到 UART2 的 `WAKE` 命令后，释放 YOLOv5n，重新进入人脸考勤。

## 常见问题

### 摄像头打不开

运行前先执行：

```bash
RkLunch-stop.sh
```

该命令会停止 Luckfox Pico 默认启动的后台程序，避免摄像头被占用。

### UART4 时间不对

程序默认使用 `CST-8` 格式化本地时间。如果显示为 1970 或日期完全不对，说明开发板系统时间本身没有校准，需要先设置系统时间、RTC 或 NTP。

### 识别不到人脸库人员

检查：

- `face_db.txt` 路径是否正确。
- 图片路径是否是开发板上的实际路径。
- 图片是否能被 OpenCV 读取。
- 人脸是否清晰、正脸、无遮挡。
- 一个人是否有多张样本图。

### LCD 没有显示

检查：

- 当前设备是否为支持 SPI LCD 的 Luckfox Pico 型号。
- `/dev/spidev0.0` 是否存在。
- 是否选择了 `LUCKFOX_PICO_PRO_MAX` 构建配置。

## 模型转换

ONNX 转 RKNN 的说明见：

```text
scripts/luckfox_onnx_to_rknn/README_CN.md
```

RKNN SDK 参考文档见 `doc/` 目录。
