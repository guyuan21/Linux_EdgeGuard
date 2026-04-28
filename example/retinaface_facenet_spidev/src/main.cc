// =============================================================================
// main.cc  —  RV1106 人脸考勤与权限管理主程序
// Platform : Luckfox Pico Pro Max (RV1106)  |  Display: 1.8" TFT (160×128)
//
// 功能：
//   1. RetinaFace 人脸检测（640×640）
//   2. FaceNet 人脸特征提取与比对（多样本均值策略）
//   3. 工人考勤打卡（冷却去重 + CSV日志）
//   4. 门禁权限判断
//   5. 1.8" TFT LCD 实时显示（160×128，SPI）
//   6. RV1106 协处理器 NPU 全程零拷贝推理
// =============================================================================

#ifndef RV1106_1103
#define RV1106_1103
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/ioctl.h>
#include <sys/time.h>
#include <termios.h>
#include <errno.h>
#include <ctype.h>
#include <poll.h>

#include <string>
#include <vector>
#include <sstream>
#include <opencv2/opencv.hpp>

#include "DEV_Config.h"
#include "LCD_Driver.h"
#include "GUI_Paint.h"
#include "retinaface_facenet.h"

extern UWORD *BlackImage;

// =============================================================================
// 配置常量
// LCD_Driver.h: LCD_1_8_WIDTH=128(短边物理), LCD_1_8_HEIGHT=160(长边物理)
// =============================================================================
#define DISP_W          160
#define DISP_H          128
#define RETINA_W        640
#define RETINA_H        640

#define CAM_W           640
#define CAM_H           480
#define ATTENDANCE_LOG  "./logs/attendance.csv"
#define UART_WAKE_DEV   "/dev/ttyS2"
#define UART_UPLOAD_DEV "/dev/ttyS4"
#define UART_BAUDRATE   B115200

// 多帧确认：连续 FACE_CONFIRM_FRAMES 帧识别同一人才触发打卡
// 避免单帧误识别
static const int CONFIRM_FRAMES = FACE_CONFIRM_FRAMES;

struct UiBanner {
    std::string title;
    std::string line1;
    std::string line2;
    time_t      updated_at = 0;
};

// =============================================================================
// LCD 显示辅助
// =============================================================================

static std::string format_time_text(time_t ts)
{
    char buf[32];
    struct tm *tm_info = localtime(&ts);
    if (!tm_info) return "N/A";
    strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", tm_info);
    return std::string(buf);
}

static void set_ui_banner(UiBanner &banner,
                          const std::string &title,
                          const std::string &line1,
                          const std::string &line2)
{
    banner.title = title;
    banner.line1 = line1;
    banner.line2 = line2;
    banner.updated_at = time(nullptr);
}

static void draw_text_line(cv::Mat &bgr, const std::string &text, int y,
                           const cv::Scalar &color, double scale = 0.33)
{
    cv::putText(bgr, text, cv::Point(4, y),
                cv::FONT_HERSHEY_SIMPLEX, scale, color, 1);
}

// 绘制顶部状态栏（FPS + 时间）
static void draw_status_bar(cv::Mat &bgr, float fps)
{
    char buf[48];
    time_t now = time(nullptr);
    struct tm *t = localtime(&now);
    snprintf(buf, sizeof(buf), "%.1ffps %02d:%02d:%02d",
             fps, t->tm_hour, t->tm_min, t->tm_sec);
    cv::putText(bgr, buf, cv::Point(2, 10),
                cv::FONT_HERSHEY_SIMPLEX, 0.28, cv::Scalar(0, 255, 0), 1);
}

static void draw_event_panel(cv::Mat &bgr, const UiBanner &banner, bool uart_ready)
{
    cv::rectangle(bgr, cv::Point(0, DISP_H - 34), cv::Point(DISP_W - 1, DISP_H - 1),
                  cv::Scalar(15, 15, 15), cv::FILLED);
    cv::line(bgr, cv::Point(0, DISP_H - 34), cv::Point(DISP_W - 1, DISP_H - 34),
             cv::Scalar(80, 80, 80), 1);

    cv::Scalar title_color = uart_ready ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 165, 255);
    draw_text_line(bgr, banner.title.empty() ? "Attendance standby" : banner.title,
                   DISP_H - 22, title_color);
    draw_text_line(bgr, banner.line1.empty() ? "Waiting for valid face..." : banner.line1,
                   DISP_H - 12, cv::Scalar(255, 255, 255), 0.27);
    draw_text_line(bgr, banner.line2.empty() ? (uart_ready ? "UART4 uplink ready" : "UART4 uplink offline") : banner.line2,
                   DISP_H - 3, cv::Scalar(180, 220, 255), 0.25);
}

// 绘制检测框 + 识别结果标签
static void draw_face_result(cv::Mat &bgr,
                              const object_detect_result *det,
                              const char *label,
                              bool is_known,
                              bool has_perm,
                              float dist)
{
    cv::Scalar box_color   = is_known ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
    cv::Scalar label_color = has_perm  ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 165, 255);

    // 检测框
    cv::rectangle(bgr,
                  cv::Point(det->box.left,  det->box.top),
                  cv::Point(det->box.right, det->box.bottom),
                  box_color, 1);

    // 姓名 + 距离
    char info[48];
    if (dist >= 0.f) snprintf(info, sizeof(info), "%s %.2f", label, dist);
    else             snprintf(info, sizeof(info), "%s --", label);
    int label_y = det->box.top > 12 ? det->box.top - 3 : det->box.bottom + 10;
    cv::putText(bgr, info,
                cv::Point(det->box.left, label_y),
                cv::FONT_HERSHEY_SIMPLEX, 0.28, label_color, 1);

    // 门禁状态小图标（右上角小方块）
    if (is_known) {
        cv::Scalar icon_c = has_perm ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
        cv::rectangle(bgr,
                      cv::Point(det->box.right - 8, det->box.top),
                      cv::Point(det->box.right,     det->box.top + 8),
                      icon_c, cv::FILLED);
    }
}

// 刷新 LCD（BGR→BGR565 转换 + SPI 传输，使用预分配缓冲）
static void lcd_flush(cv::Mat &bgr, cv::Mat &bgr565)
{
    cv::cvtColor(bgr, bgr565, cv::COLOR_BGR2BGR565);
    Paint_DrawImage((unsigned char *)bgr565.data, 0, 0, DISP_W, DISP_H);
    LCD_Display(BlackImage);
}

// =============================================================================
// 多帧确认状态
// =============================================================================
struct ConfirmState {
    std::string pending_name;
    int         confirm_count = 0;
};

enum DetectState {
    DETECT_STATE_ACTIVE = 0,
    DETECT_STATE_IDLE   = 1,
};

static int open_uart_port(const char *dev_path)
{
    int fd = open(dev_path, O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd < 0) {
        printf("[UART] open %s failed: %s\n", dev_path, strerror(errno));
        return -1;
    }

    struct termios tty;
    memset(&tty, 0, sizeof(tty));
    if (tcgetattr(fd, &tty) != 0) {
        printf("[UART] tcgetattr failed: %s\n", strerror(errno));
        close(fd);
        return -1;
    }

    cfsetospeed(&tty, UART_BAUDRATE);
    cfsetispeed(&tty, UART_BAUDRATE);
    tty.c_cflag = (tty.c_cflag & ~CSIZE) | CS8;
    tty.c_iflag &= ~(IGNBRK | IXON | IXOFF | IXANY);
    tty.c_lflag = 0;
    tty.c_oflag = 0;
    tty.c_cc[VMIN]  = 0;
    tty.c_cc[VTIME] = 1;
    tty.c_cflag |= (CLOCAL | CREAD);
    tty.c_cflag &= ~(PARENB | PARODD);
    tty.c_cflag &= ~CSTOPB;
    tty.c_cflag &= ~CRTSCTS;

    if (tcsetattr(fd, TCSANOW, &tty) != 0) {
        printf("[UART] tcsetattr failed: %s\n", strerror(errno));
        close(fd);
        return -1;
    }

    tcflush(fd, TCIOFLUSH);
    printf("[UART] ready: %s 115200-8N1\n", dev_path);
    return fd;
}

static int open_wake_input(const char *dev_path, bool *using_stdin_fallback)
{
    if (using_stdin_fallback) *using_stdin_fallback = false;

    if (strcmp(dev_path, UART_WAKE_DEV) == 0) {
        if (isatty(STDIN_FILENO)) {
            if (using_stdin_fallback) *using_stdin_fallback = true;
            printf("[UART] wake input: ttyS2 debug console stdin, send WAKE + Enter\n");
            return STDIN_FILENO;
        }

        printf("[UART] debug console stdin unavailable, try opening %s directly\n", dev_path);
    }

    return open_uart_port(dev_path);
}

static void uart_send_line(int fd, const std::string &line)
{
    if (fd < 0 || line.empty()) return;
    std::string payload = line;
    if (payload.back() != '\n') payload.push_back('\n');
    ssize_t ret = write(fd, payload.c_str(), payload.size());
    if (ret < 0 && errno != EAGAIN) {
        printf("[UART] write failed: %s\n", strerror(errno));
    }
}

static std::string sanitize_uart_field(const std::string &text)
{
    std::string out = text;
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i] == '|' || out[i] == '=' || out[i] == '\r' || out[i] == '\n') {
            out[i] = '_';
        }
    }
    return out;
}

static std::string build_attendance_packet(const std::string &name,
                                           int worker_id,
                                           bool has_permission,
                                           float distance,
                                           const std::string &checkin_time)
{
    char buf[256];
    snprintf(buf, sizeof(buf),
             "ATTEND|name=%s|worker_id=%d|perm=%d|dist=%.3f|time=%s",
             sanitize_uart_field(name).c_str(),
             worker_id,
             has_permission ? 1 : 0,
             distance,
             sanitize_uart_field(checkin_time).c_str());
    return std::string(buf);
}

static std::string build_uart_status_text(bool wake_ready, bool upload_ready)
{
    char buf[64];
    snprintf(buf, sizeof(buf),
             "RX:%s  TX:%s",
             wake_ready ? "UART2 OK" : "UART2 OFF",
             upload_ready ? "UART4 OK" : "UART4 OFF");
    return std::string(buf);
}

static void reset_confirm_states(ConfirmState *confirm_states, int count)
{
    if (!confirm_states || count <= 0) return;
    for (int i = 0; i < count; ++i) {
        confirm_states[i].pending_name.clear();
        confirm_states[i].confirm_count = 0;
    }
}

static std::string trim_uart_command(const std::string &text)
{
    size_t start = 0;
    while (start < text.size() && isspace((unsigned char)text[start])) start++;

    size_t end = text.size();
    while (end > start && isspace((unsigned char)text[end - 1])) end--;

    return text.substr(start, end - start);
}

static std::string normalize_uart_command(const std::string &text)
{
    std::string normalized = trim_uart_command(text);
    for (size_t i = 0; i < normalized.size(); ++i) {
        normalized[i] = (char)toupper((unsigned char)normalized[i]);
    }
    return normalized;
}

static bool is_uart_wake_command(const std::string &cmd)
{
    if (cmd.empty()) return false;
    return cmd == "WAKE" ||
           cmd == "START" ||
           cmd == "RESUME" ||
           cmd == "WAKE:CHECKIN" ||
           cmd == "CMD|ACTION=WAKE" ||
           cmd == "CMD|ACTION=START";
}

static bool poll_uart_wake_command(int fd, std::string &rx_buffer)
{
    if (fd < 0) return false;

    char temp[128];
    bool wake_requested = false;

    while (true) {
        struct pollfd pfd;
        memset(&pfd, 0, sizeof(pfd));
        pfd.fd = fd;
        pfd.events = POLLIN;

        int poll_ret = poll(&pfd, 1, 0);
        if (poll_ret <= 0) {
            if (poll_ret < 0 && errno != EINTR) {
                printf("[UART] poll failed: %s\n", strerror(errno));
            }
            break;
        }
        if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
            printf("[UART] wake input disconnected or invalid, revents=0x%x\n", pfd.revents);
            break;
        }
        if ((pfd.revents & POLLIN) == 0) break;

        ssize_t n = read(fd, temp, sizeof(temp));
        if (n <= 0) {
            if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK) {
                printf("[UART] read failed: %s\n", strerror(errno));
            }
            break;
        }

        rx_buffer.append(temp, (size_t)n);
        size_t pos = std::string::npos;
        while ((pos = rx_buffer.find_first_of("\r\n")) != std::string::npos) {
            std::string line = rx_buffer.substr(0, pos);
            rx_buffer.erase(0, pos + 1);
            line = normalize_uart_command(line);
            if (line.empty()) continue;

            printf("[UART] recv cmd: %s\n", line.c_str());
            if (is_uart_wake_command(line)) {
                wake_requested = true;
            }
        }

        if (rx_buffer.size() > 256) {
            rx_buffer.erase(0, rx_buffer.size() - 128);
        }
    }

    return wake_requested;
}

static bool open_camera_capture(cv::VideoCapture &cap, cv::Mat &first_frame)
{
    if (cap.isOpened()) cap.release();

    if (!cap.open(0)) {
        printf("[Main] Camera open failed.\n");
        return false;
    }
    cap.set(cv::CAP_PROP_FRAME_WIDTH,  CAM_W);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, CAM_H);

    cap >> first_frame;
    if (first_frame.empty()) {
        printf("[Main] Camera first frame empty, check sensor/ISP.\n");
        cap.release();
        return false;
    }

    printf("[Main] Camera ready  actual=%dx%d\n", first_frame.cols, first_frame.rows);
    printf("[Main] Camera init done.\n");
    return true;
}

// =============================================================================
// 安全退出信号处理
// =============================================================================
static volatile bool g_running = true;
static void sig_handler(int) { g_running = false; }

// =============================================================================
// main
// =============================================================================
int main(int argc, char **argv)
{
    if (argc < 4) {
        printf("Usage: %s <retina.rknn> <facenet.rknn> <face_db.txt> [attendance.csv]\n", argv[0]);
        printf("  face_db.txt format: <name> <worker_id> <perm(0/1)> <img_or_dir1> [img_or_dir2 ...]\n");
        return -1;
    }

    signal(SIGINT,  sig_handler);
    signal(SIGTERM, sig_handler);

    const char *retina_path  = argv[1];
    const char *facenet_path = argv[2];
    const char *db_path      = argv[3];
    const char *log_path     = (argc >= 5) ? argv[4] : ATTENDANCE_LOG;
    const char *uart_wake_dev   = getenv("ATTENDANCE_UART_WAKE_DEV");
    const char *uart_upload_dev = getenv("ATTENDANCE_UART_UPLOAD_DEV");
    if (!uart_wake_dev || !uart_wake_dev[0]) uart_wake_dev = UART_WAKE_DEV;
    if (!uart_upload_dev || !uart_upload_dev[0]) uart_upload_dev = UART_UPLOAD_DEV;

    cv::setNumThreads(1);

    system("RkLunch-stop.sh");

    // -------------------------------------------------------------------------
    // 设备型号检测（仅 Pro Max 有 SPI LCD）
    // -------------------------------------------------------------------------
    bool disp_on = false;
    {
        FILE *fp = fopen("/proc/device-tree/model", "r");
        if (fp) {
            char model[64] = {};
            fgets(model, sizeof(model), fp);
            fclose(fp);
            // 去掉末尾换行
            size_t len = strlen(model);
            if (len && model[len-1] == '\n') model[len-1] = '\0';
            printf("[SYS] Device: %s\n", model);
            // Pro Max 系列均开启显示
            if (strstr(model, "Pico") != nullptr) disp_on = true;
        }
        // 额外检查 SPI 设备节点
        if (access("/dev/spidev0.0", F_OK) != 0) disp_on = false;
    }

    // -------------------------------------------------------------------------
    // LCD 初始化（1.8"  160×128）
    // -------------------------------------------------------------------------
    if (disp_on) {
        if (DEV_ModuleInit() != 0) {
            printf("[LCD] GPIO init fail, display disabled.\n");
            disp_on = false;
        } else {
            LCD_SCAN_DIR scan = SCAN_DIR_DFT;
            LCD_Init(scan, 800);
            DEV_HARDWARE_SPI_setSpeed(30 * 1000 * 1000);   // Pro Max 支持 30MHz
            Paint_CreatImage();
            Paint_Clear(WHITE);
            LCD_BL_1;
            LCD_Display(BlackImage);
            printf("[LCD] 1.8\" TFT ready  %dx%d\n", DISP_W, DISP_H);
        }
    } else {
        printf("[LCD] Screen OFF (headless mode)\n");
    }

    // -------------------------------------------------------------------------
    // 模型初始化
    // -------------------------------------------------------------------------
    rknn_app_context_t retina_ctx, facenet_ctx;
    memset(&retina_ctx,  0, sizeof(retina_ctx));
    memset(&facenet_ctx, 0, sizeof(facenet_ctx));

    if (init_retinaface_facenet_model(retina_path, facenet_path,
                                       &retina_ctx, &facenet_ctx) != 0) {
        printf("[Main] Model init failed.\n");
        return -1;
    }

    // -------------------------------------------------------------------------
    // 人脸数据库加载
    // 先加载图库，再打开摄像头，降低启动峰值内存
    // -------------------------------------------------------------------------
    int db_count = load_face_db(db_path, &retina_ctx, &facenet_ctx);
    if (db_count == 0) {
        printf("[Main] WARNING: face_db empty, all faces will be STRANGER.\n");
    }

    // -------------------------------------------------------------------------
    // 摄像头初始化
    // -------------------------------------------------------------------------
    cv::VideoCapture cap;
    cv::Mat probe;
    if (!open_camera_capture(cap, probe)) {
        return -1;
    }

    bool uart_wake_stdio = false;
    int uart_wake_fd = open_wake_input(uart_wake_dev, &uart_wake_stdio);
    int uart_tx_fd   = open_uart_port(uart_upload_dev);
    bool uart_wake_ready = (uart_wake_fd >= 0);
    bool uart_tx_ready   = (uart_tx_fd >= 0);

    // -------------------------------------------------------------------------
    // 工作缓冲区（全部预分配，主循环零动态分配）
    // -------------------------------------------------------------------------
    cv::Mat bgr_cam = probe;
    cv::Mat bgr(DISP_H, DISP_W, CV_8UC3);
    // retina_input 直接映射 NPU 内存（零拷贝）
    cv::Mat retina_input(RETINA_H, RETINA_W, CV_8UC3,
                         retina_ctx.input_mems[0]->virt_addr);
    // LCD 刷新缓冲预分配，避免每帧 cv::cvtColor 内部 new
    cv::Mat bgr565(DISP_H, DISP_W, CV_8UC2);
    image_transform_t retina_transform;
    memset(&retina_transform, 0, sizeof(retina_transform));

    float feat[FACENET_FEAT_DIM];
    object_detect_result_list od_results;
    memset(&od_results, 0, sizeof(od_results));

    // FPS 计算
    struct timeval tv0, tv1;
    float fps = 0.f;

    // 多帧确认状态（每个检测槽位一个）
    ConfirmState confirm[MAX_DETECT_FACES];
    UiBanner ui_banner;
    set_ui_banner(ui_banner,
                  "考勤待机",
                  "等待有效人脸...",
                  build_uart_status_text(uart_wake_ready, uart_tx_ready));
    DetectState detect_state = DETECT_STATE_ACTIVE;
    std::string uart_rx_buffer;

    printf("[Main] Loop start. Press Ctrl+C to exit.\n");

    // -------------------------------------------------------------------------
    // 主循环
    // -------------------------------------------------------------------------
    while (g_running) {
        if (detect_state == DETECT_STATE_IDLE) {
            if (poll_uart_wake_command(uart_wake_fd, uart_rx_buffer)) {
                if (open_camera_capture(cap, probe)) {
                    bgr_cam = probe;
                    reset_confirm_states(confirm, MAX_DETECT_FACES);
                    detect_state = DETECT_STATE_ACTIVE;
                    set_ui_banner(ui_banner,
                                  "串口唤醒成功",
                                  uart_wake_stdio ? "调试串口恢复人脸检测" : "UART2 恢复人脸检测",
                                  "等待有效人脸...");
                    printf("[Main] Wake command received, detector resumed.\n");
                } else {
                    set_ui_banner(ui_banner,
                                  "串口唤醒失败",
                                  "摄像头打开失败",
                                  "请检查 sensor/ISP");
                }
            }

            if (disp_on) {
                bgr.setTo(cv::Scalar(0, 0, 0));
                draw_status_bar(bgr, 0.f);
                draw_event_panel(bgr, ui_banner, uart_tx_ready);
                lcd_flush(bgr, bgr565);
            }

            usleep(100000);
            continue;
        }

        gettimeofday(&tv0, nullptr);
        time_t frame_now = time(nullptr);

        // 1. 采集原生帧
        cap >> bgr_cam;
        if (bgr_cam.empty()) { usleep(5000); continue; }

        // 2. 缩放到显示尺寸（用于绘制框和LCD输出）
        cv::resize(bgr_cam, bgr,
                   cv::Size(DISP_W, DISP_H), 0, 0, cv::INTER_LINEAR);

        // 3. 缩放到 RetinaFace 输入（零拷贝写入NPU内存）
        letterbox_to_mat(bgr_cam, retina_input, &retina_transform);

        // 3. RetinaFace 推理
        if (inference_retinaface_model(&retina_ctx, &od_results) != 0) {
            printf("[Main] Retina inference error\n");
            continue;
        }

        // 4. 逐人脸处理
        for (int i = 0; i < od_results.count; i++) {
            object_detect_result *det = &od_results.results[i];
            object_detect_result draw_det = *det;

            // 坐标先从 Retina letterbox 空间还原回原始相机空间
            int cam_left   = det->box.left;
            int cam_top    = det->box.top;
            int cam_right  = det->box.right;
            int cam_bottom = det->box.bottom;
            if (!map_coordinates(retina_transform, &cam_left, &cam_top) ||
                !map_coordinates(retina_transform, &cam_right, &cam_bottom)) {
                continue;
            }

            // 边界保护
            cam_left   = std::max(0, cam_left);
            cam_top    = std::max(0, cam_top);
            cam_right  = std::min(bgr_cam.cols - 1, cam_right);
            cam_bottom = std::min(bgr_cam.rows - 1, cam_bottom);

            int bw = cam_right  - cam_left;
            int bh = cam_bottom - cam_top;
            if (bw < MIN_FACE_ROI_SIZE || bh < MIN_FACE_ROI_SIZE) continue;

            cv::Mat face_roi;
            if (!align_face_from_detection(bgr_cam, det, &retina_transform, face_roi)) {
                cv::Rect roi(cam_left, cam_top, bw, bh);
                face_roi = bgr_cam(roi).clone();
            }

            // 5. FaceNet 特征提取（零拷贝）
            extract_face_feature(&facenet_ctx, face_roi, feat);

            // 6. 比对
            float best_dist = get_face_db().empty() ? -1.f : 9999.f;
            const FaceEntry *match = match_face(feat, &best_dist);

            std::string face_label = "STRANGER";
            if (match) {
                char face_buf[96];
                snprintf(face_buf, sizeof(face_buf), "%s#%d", match->name.c_str(), match->worker_id);
                face_label = face_buf;
            }
            const char *label    = face_label.c_str();
            bool        is_known = (match != nullptr);
            bool        has_perm = is_known && match->has_permission;

            // 7. 多帧确认防抖
            if (i < MAX_DETECT_FACES) {
                if (confirm[i].pending_name == label) {
                    confirm[i].confirm_count++;
                } else {
                    confirm[i].pending_name  = label;
                    confirm[i].confirm_count = 1;
                }

                if (is_known && confirm[i].confirm_count >= CONFIRM_FRAMES) {
                    // 触发一次考勤
                    if (record_attendance(match)) {
                        // 每次成功打卡后保存日志
                        save_attendance_log(log_path);

                        std::string ts = format_time_text(frame_now);
                        char info_line[128];
                        snprintf(info_line, sizeof(info_line),
                                 "工号:%d 姓名:%s", match->worker_id, match->name.c_str());
                        char detail_line[160];
                        snprintf(detail_line, sizeof(detail_line),
                                 "打卡:%s 检测进入待机", ts.c_str());
                        set_ui_banner(ui_banner, "考勤打卡成功", info_line, detail_line);

                        printf("[ATTEND] 考勤打卡成功 | 姓名=%s | 工号=%d | 打卡时间=%s | 状态=进入待机\n",
                               match->name.c_str(), match->worker_id, ts.c_str());
                        uart_send_line(uart_tx_fd,
                                       build_attendance_packet(match->name,
                                                               match->worker_id,
                                                               match->has_permission,
                                                               best_dist,
                                                               ts));
                        detect_state = DETECT_STATE_IDLE;
                        reset_confirm_states(confirm, MAX_DETECT_FACES);
                        if (cap.isOpened()) cap.release();
                        set_ui_banner(ui_banner,
                                      "检测已待机",
                                      uart_wake_stdio ? "调试串口输入 WAKE 唤醒" : "UART2 发送 WAKE 唤醒",
                                      build_uart_status_text(uart_wake_ready, uart_tx_ready));
                        printf("[Main] Attendance finished, detector entered standby.\n");
                    }
                    confirm[i].confirm_count = 0;   // 重置，等待下次
                }
            }

            // 9. 绘制到帧缓冲
            draw_det.box.left   = cam_left;
            draw_det.box.top    = cam_top;
            draw_det.box.right  = cam_right;
            draw_det.box.bottom = cam_bottom;
            scale_coordinates(bgr_cam.size(), bgr.size(), &draw_det.box.left,  &draw_det.box.top);
            scale_coordinates(bgr_cam.size(), bgr.size(), &draw_det.box.right, &draw_det.box.bottom);
            draw_face_result(bgr, &draw_det, label, is_known, has_perm, best_dist);

            if (detect_state == DETECT_STATE_IDLE) break;
        }

        for (int i = od_results.count; i < MAX_DETECT_FACES && detect_state == DETECT_STATE_ACTIVE; ++i) {
            confirm[i].pending_name.clear();
            confirm[i].confirm_count = 0;
        }

        // 10. 状态栏 + LCD 刷新
        if (disp_on) {
            draw_status_bar(bgr, fps);
            draw_event_panel(bgr, ui_banner, uart_tx_ready);
            lcd_flush(bgr, bgr565);
        }

        // FPS 计算
        gettimeofday(&tv1, nullptr);
        float elapsed = (tv1.tv_sec - tv0.tv_sec) * 1e6f + (tv1.tv_usec - tv0.tv_usec);
        if (elapsed > 0.f) fps = 1e6f / elapsed;
    }

    // -------------------------------------------------------------------------
    // 清理
    // -------------------------------------------------------------------------
    printf("[Main] Saving attendance log...\n");
    save_attendance_log(log_path);

    cap.release();
    release_facenet_model(&facenet_ctx);
    release_retinaface_model(&retina_ctx);
    if (uart_wake_fd >= 0 && !uart_wake_stdio) close(uart_wake_fd);
    if (uart_tx_fd >= 0) close(uart_tx_fd);
    if (disp_on) DEV_ModuleExit();

    printf("[Main] Clean exit.\n");
    return 0;
}
