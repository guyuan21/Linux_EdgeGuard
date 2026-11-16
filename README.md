# Qt 多路视频监控客户端

基于 **C++、Qt Widgets、FFmpeg 和 SQLite** 的桌面视频监控客户端，支持网络摄像头发现、RTSP 拉流、多宫格预览、设备远程控制、检测事件展示及监控方案保存。

本仓库对应原本地目录 `Linux-QT-RTSP-master`，只包含客户端。RV1106 摄像头采集、RKNN 推理和编码推流程序需要单独部署。

## 功能与实现范围

- 视频预览：通过 FFmpeg 打开 RTSP，解码后转为 RGB，以 QImage/QPixmap 在 Qt 界面显示。
- 多路界面：支持 1/4/9/16 宫格和单路全屏；布局能力不代表已完成对应路数的性能验收。
- 设备发现：UDP 8888 广播搜索设备，读取设备名称、IP 和 RTSP 地址。
- 设备控制：客户端监听 TCP 8890，摄像头端收到连接请求后主动回连；支持界面发送云台、AI 开关和检测区域等命令。
- 区域与类别配置：支持鼠标绘制 ROI、归一化区域传递及类别选择。
- 方案管理：通过 Qt SQL/SQLite 保存摄像头地址和功能方案。
- 图像管理：支持截图及报警图片相册。
- 基础重连：拉流异常后尝试重新连接，后台线程处理视频，信号槽通知界面。

**当前源码采用软件解码与软件转色。没有将 MPP 硬解、RGA 转色、OpenGL 渲染、多路 CPU 性能数据作为本版本已完成能力。** 板端 WSL/SSH 目录里单独进行的缓冲池、超时和硬解实验，不会自动包含在本地副本中。

## 整体流程

```mermaid
flowchart LR
    D[自动发现窗口] <-->|UDP 8888| C[摄像头终端]
    D --> T[发送上位机IP及TCP端口]
    C -->|主动回连| S[Qt TCP服务端8890]
    S <-->|控制与检测结果| C
    C -->|RTSP/RTP| F[FFmpeg解码与转色]
    F --> M[后台Model线程]
    M -->|信号槽| V[Qt视频界面]
    V --> P[方案配置与SQLite]
```

## 目录说明

```text
src/
  main.cpp                 程序入口
  model/                   FFmpeg拉流、解码与帧处理
  view/                    主界面、视频窗口、方案及相册
  controller/              业务控制、TCP通信、UDP发现
icon/                      界面资源
readme-picture/            原项目界面示意图
docs/                      原项目设计与协议参考文档
rtsp.pro                   QMake构建文件
```

## Linux / ARM64 构建

需要 Qt 5、Qt SQL SQLite 驱动及 FFmpeg 开发库。Ubuntu 上可使用：

```sh
sudo apt update
sudo apt install build-essential qtbase5-dev qt5-qmake \
  libqt5sql5-sqlite pkg-config \
  libavcodec-dev libavformat-dev libavutil-dev libswscale-dev
```

原 `rtsp.pro` 的 Linux 分支包含 x86_64 固定库路径。在 ARM64 设备构建时，应将该分支替换为：

```qmake
unix:!macx {
    CONFIG += link_pkgconfig
    PKGCONFIG += libavcodec libavformat libavutil libswscale
}
```

```sh
mkdir -p build
cd build
qmake ../rtsp.pro
make -j2
./rtsp
```

通过 SSH/串口启动、且板端已运行 X11 桌面时，可以指定显示：

```sh
DISPLAY=:0 ./rtsp
```

DISPLAY/Xauthority取决于实际桌面会话，不能以开启全局访问控制代替正确配置。

若局域网发现受到代理环境干扰，可只对本次进程清除代理：

```sh
env -u http_proxy -u https_proxy -u all_proxy \
    -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
    DISPLAY=:0 ./rtsp
```

Windows 需要对应 Qt Kit 和匹配架构的 FFmpeg 开发包，并按本机安装位置调整 `rtsp.pro` 的 `FFMPEG_PATH`。

## 使用步骤

1. 摄像头端与客户端接入同一可互通局域网，先启动摄像头端程序。
2. 打开客户端，进入添加摄像头，选择自动发现并刷新。
3. 选择设备，点击连接并确认添加；发现协议会携带实际RTSP端口。
4. 测试图像、AI控制和云台；实际支持哪些指令取决于摄像头端版本。
5. 按需保存方案、截图或浏览报警相册。

“设备已发现”“TCP已连接”“视频可解码显示”是不同验收点，应分别检查。

## 待完善与排查

- TCP接收需要进一步完善按消息边界缓存与拆包，不能把一次readAll当成一条完整消息。
- 外部内存构造QImage时需要保证图像生命周期，避免被下一帧覆盖。
- 网络读取中断、退出超时、重连退避和长期稳定性仍需专项验证。
- 当前检测事件处理不等于已经完成客户端目标框叠加；ROI交互框与目标框应区分。
- FFmpeg转色警告涉及像素格式、颜色范围和可用加速实现，不等于网络连接失败。
- 多路测试应同时记录CPU统计口径、内存、帧率、延迟和重连次数。

本次仓库内容整理未执行新的编译或板端测试，不宣称全部功能测试通过。

## 来源说明

本项目基于本地保存的 [Tomorrow-star-618/Linux-QT-RTSP](https://github.com/Tomorrow-star-618/Linux-QT-RTSP) 项目整理，保留源码中的作者与版权标注。原图和 `docs` 中的说明供参考，可能包含其它分支的能力，以当前源码为准。未核实完整上游授权条款前，不另行添加或宣称 MIT 等许可证。
