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

#include <string>
#include <vector>
#include <unordered_map>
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

// 多帧确认：连续 FACE_CONFIRM_FRAMES 帧识别同一人才触发打卡
// 避免单帧误识别
static const int CONFIRM_FRAMES = FACE_CONFIRM_FRAMES;

// =============================================================================
// LCD 显示辅助
// =============================================================================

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
    if (!cap.open(0)) {
        printf("[Main] Camera open failed.\n");
        return -1;
    }
    cap.set(cv::CAP_PROP_FRAME_WIDTH,   CAM_W);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT,  CAM_H);

    cv::Mat probe;
    cap >> probe;
    if (probe.empty()) {
        printf("[Main] Camera first frame empty, check sensor/ISP.\n");
        return -1;
    }
    printf("[Main] Camera ready  actual=%dx%d\n", probe.cols, probe.rows);
    printf("[Main] Camera init done.\n");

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

    printf("[Main] Loop start. Press Ctrl+C to exit.\n");

    // -------------------------------------------------------------------------
    // 主循环
    // -------------------------------------------------------------------------
    while (g_running) {
        gettimeofday(&tv0, nullptr);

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

            const char *label    = match ? match->name.c_str() : "STRANGER";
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
                    }
                    confirm[i].confirm_count = 0;   // 重置，等待下次
                }
            }

            // 8. 串口日志
            printf("[Det #%d] (%3d,%3d,%3d,%3d) conf=%.2f  %-16s  dist=%.3f  perm=%s\n",
                   i,
                   cam_left, cam_top, cam_right, cam_bottom,
                   det->prop, label, best_dist,
                   has_perm ? "Y" : (is_known ? "N" : "-"));

            // 9. 绘制到帧缓冲
            draw_det.box.left   = cam_left;
            draw_det.box.top    = cam_top;
            draw_det.box.right  = cam_right;
            draw_det.box.bottom = cam_bottom;
            scale_coordinates(bgr_cam.size(), bgr.size(), &draw_det.box.left,  &draw_det.box.top);
            scale_coordinates(bgr_cam.size(), bgr.size(), &draw_det.box.right, &draw_det.box.bottom);
            draw_face_result(bgr, &draw_det, label, is_known, has_perm, best_dist);
        }

        for (int i = od_results.count; i < MAX_DETECT_FACES; ++i) {
            confirm[i].pending_name.clear();
            confirm[i].confirm_count = 0;
        }

        // 10. 状态栏 + LCD 刷新
        if (disp_on) {
            draw_status_bar(bgr, fps);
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
    if (disp_on) DEV_ModuleExit();

    printf("[Main] Clean exit.\n");
    return 0;
}
