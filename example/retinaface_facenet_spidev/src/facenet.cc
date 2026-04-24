// =============================================================================
// facenet.cc  —  FaceNet 特征提取 + 人脸数据库 + 考勤管理
// Platform : Luckfox Pico Pro Max (RV1106)
// =============================================================================
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <dirent.h>
#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <unordered_map>
#include <vector>

#include "retinaface_facenet.h"

// =============================================================================
// 全局状态
// =============================================================================
static std::vector<FaceEntry>          g_face_db;
static std::vector<AttendanceRecord>   g_attendance_log;
static std::unordered_map<int, time_t> g_last_checkin;  // key=worker_id

static const cv::Point2f kFaceAlignTemplate[5] = {
    cv::Point2f(54.7066f, 73.8520f),
    cv::Point2f(105.0454f, 73.5734f),
    cv::Point2f(80.0360f, 102.4808f),
    cv::Point2f(59.3561f, 131.9507f),
    cv::Point2f(101.0427f, 131.7195f),
};

// =============================================================================
// 工具函数
// =============================================================================
static bool has_supported_face_ext(const std::string &path)
{
    const char *dot = strrchr(path.c_str(), '.');
    if (!dot) return false;

    std::string ext(dot + 1);
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return (ext == "jpg" || ext == "jpeg" || ext == "png");
}

static bool is_directory_path(const std::string &path)
{
    struct stat st;
    return (stat(path.c_str(), &st) == 0) && S_ISDIR(st.st_mode);
}

static std::string join_path(const std::string &base, const std::string &name)
{
    if (name.empty()) return base;
    if (!name.empty() && name[0] == '/') return name;
    if (base.empty() || base == ".") return name;
    return base + "/" + name;
}

static void collect_face_images_from_dir(const std::string &dir_path,
                                         std::vector<std::string> &paths)
{
    DIR *dir = opendir(dir_path.c_str());
    if (!dir) {
        printf("[DB] Cannot open dir: %s\n", dir_path.c_str());
        return;
    }

    std::vector<std::string> file_names;
    struct dirent *entry = nullptr;
    while ((entry = readdir(dir)) != nullptr) {
        if (entry->d_name[0] == '.') continue;
        std::string full_path = join_path(dir_path, entry->d_name);
        if (is_directory_path(full_path)) continue;
        if (has_supported_face_ext(full_path)) file_names.push_back(full_path);
    }
    closedir(dir);

    std::sort(file_names.begin(), file_names.end());
    paths.insert(paths.end(), file_names.begin(), file_names.end());
}

static void resolve_face_token_paths(const std::string &db_dir,
                                     const std::string &token,
                                     std::vector<std::string> &paths)
{
    if (token.empty() || token == "-") return;

    std::string resolved = join_path(db_dir, token);
    if (is_directory_path(resolved)) {
        collect_face_images_from_dir(resolved, paths);
        return;
    }

    if (!has_supported_face_ext(resolved)) {
        printf("[DB] Skip unsupported token: %s\n", resolved.c_str());
        return;
    }
    paths.push_back(resolved);
}

static bool decode_face_image(const std::string &img_path, cv::Mat &img_bgr)
{
    img_bgr = cv::imread(img_path, cv::IMREAD_COLOR);
    if (img_bgr.empty()) {
        printf("[DB] Skip (unreadable): %s\n", img_path.c_str());
        return false;
    }

    if (img_bgr.cols > FACE_DB_MAX_IMAGE_EDGE || img_bgr.rows > FACE_DB_MAX_IMAGE_EDGE) {
        const float scale = std::min((float)FACE_DB_MAX_IMAGE_EDGE / img_bgr.cols,
                                     (float)FACE_DB_MAX_IMAGE_EDGE / img_bgr.rows);
        cv::resize(img_bgr, img_bgr, cv::Size(), scale, scale, cv::INTER_AREA);
    }
    return true;
}

static void accumulate_face_feature(FaceEntry &entry, const float *feat)
{
    entry.sample_count++;
    if (entry.sample_count == 1) {
        memcpy(entry.feature, feat, sizeof(entry.feature));
        return;
    }

    for (int i = 0; i < FACENET_FEAT_DIM; ++i) {
        entry.feature[i] += (feat[i] - entry.feature[i]) / entry.sample_count;
    }
    l2_normalize(entry.feature);
}

static bool map_detection_to_source(const object_detect_result *det,
                                    const image_transform_t *transform,
                                    object_detect_result *mapped_det)
{
    if (!det || !mapped_det) return false;
    *mapped_det = *det;

    if (!transform) return true;

    if (!map_coordinates(*transform, &mapped_det->box.left,  &mapped_det->box.top) ||
        !map_coordinates(*transform, &mapped_det->box.right, &mapped_det->box.bottom)) {
        return false;
    }

    for (int i = 0; i < 5; ++i) {
        if (!map_coordinates(*transform, &mapped_det->point[i].x, &mapped_det->point[i].y)) {
            return false;
        }
    }
    return true;
}

static bool crop_face_from_detection(const cv::Mat &src_bgr,
                                     const object_detect_result &det,
                                     cv::Mat &face_roi)
{
    if (src_bgr.empty()) return false;

    int left   = std::max(0, det.box.left);
    int top    = std::max(0, det.box.top);
    int right  = std::min(src_bgr.cols - 1, det.box.right);
    int bottom = std::min(src_bgr.rows - 1, det.box.bottom);
    int width  = right - left;
    int height = bottom - top;
    if (width < MIN_FACE_ROI_SIZE || height < MIN_FACE_ROI_SIZE) return false;

    face_roi = src_bgr(cv::Rect(left, top, width, height)).clone();
    return !face_roi.empty();
}

bool align_face_from_detection(const cv::Mat &src_bgr,
                               const object_detect_result *det,
                               const image_transform_t *transform,
                               cv::Mat &aligned_face)
{
    aligned_face.release();
    if (src_bgr.empty() || !det) return false;

    object_detect_result mapped_det;
    if (!map_detection_to_source(det, transform, &mapped_det)) return false;

    cv::Point2f src_points[3] = {
        cv::Point2f((float)mapped_det.point[0].x, (float)mapped_det.point[0].y),
        cv::Point2f((float)mapped_det.point[1].x, (float)mapped_det.point[1].y),
        cv::Point2f((float)mapped_det.point[2].x, (float)mapped_det.point[2].y),
    };
    cv::Point2f dst_points[3] = {
        kFaceAlignTemplate[0],
        kFaceAlignTemplate[1],
        kFaceAlignTemplate[2],
    };

    cv::Mat affine = cv::getAffineTransform(src_points, dst_points);
    if (affine.empty()) {
        return crop_face_from_detection(src_bgr, mapped_det, aligned_face);
    }

    cv::warpAffine(src_bgr, aligned_face, affine,
                   cv::Size(FACENET_INPUT_W, FACENET_INPUT_H),
                   cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

    if (aligned_face.empty()) {
        return crop_face_from_detection(src_bgr, mapped_det, aligned_face);
    }
    return true;
}

static bool detect_and_align_face(rknn_app_context_t *retina_ctx,
                                  const cv::Mat &img_bgr,
                                  cv::Mat &aligned_face)
{
    aligned_face.release();
    if (!retina_ctx || img_bgr.empty()) return false;

    cv::Mat retina_input(RETINA_INPUT_H, RETINA_INPUT_W, CV_8UC3,
                         retina_ctx->input_mems[0]->virt_addr);
    image_transform_t transform;
    memset(&transform, 0, sizeof(transform));
    letterbox_to_mat(img_bgr, retina_input, &transform);

    object_detect_result_list od_results;
    memset(&od_results, 0, sizeof(od_results));
    if (inference_retinaface_model(retina_ctx, &od_results) != 0 || od_results.count <= 0) {
        return false;
    }

    int best_idx = 0;
    float best_score = -1.f;
    for (int i = 0; i < od_results.count; ++i) {
        const object_detect_result &det = od_results.results[i];
        const float area = (float)(det.box.right - det.box.left) * (det.box.bottom - det.box.top);
        const float score = det.prop + area * 1e-5f;
        if (score > best_score) {
            best_score = score;
            best_idx = i;
        }
    }

    return align_face_from_detection(img_bgr, &od_results.results[best_idx], &transform, aligned_face);
}

// =============================================================================
// 模型初始化（单模型，供独立使用）
// =============================================================================
int init_facenet_model(const char *model_path, rknn_app_context_t *app_ctx)
{
    rknn_context ctx = 0;
    int ret = rknn_init(&ctx, (char *)model_path, 0, 0, NULL);
    if (ret < 0) { printf("[FaceNet] rknn_init fail ret=%d\n", ret); return -1; }

    rknn_input_output_num io_num;
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC) { printf("[FaceNet] query io_num fail\n"); return -1; }

    // --- 输入属性 ---
    rknn_tensor_attr input_attrs[io_num.n_input];
    memset(input_attrs, 0, sizeof(input_attrs));
    for (uint32_t i = 0; i < io_num.n_input; i++) {
        input_attrs[i].index = i;
        rknn_query(ctx, RKNN_QUERY_NATIVE_INPUT_ATTR, &input_attrs[i], sizeof(rknn_tensor_attr));
    }

    // --- 输出属性 ---
    rknn_tensor_attr output_attrs[io_num.n_output];
    memset(output_attrs, 0, sizeof(output_attrs));
    for (uint32_t i = 0; i < io_num.n_output; i++) {
        output_attrs[i].index = i;
        rknn_query(ctx, RKNN_QUERY_NATIVE_NHWC_OUTPUT_ATTR, &output_attrs[i], sizeof(rknn_tensor_attr));
    }

    // --- Zero-copy 输入内存（UINT8 NHWC）---
    input_attrs[0].type = RKNN_TENSOR_UINT8;
    input_attrs[0].fmt  = RKNN_TENSOR_NHWC;
    app_ctx->input_mems[0] = rknn_create_mem(ctx, input_attrs[0].size_with_stride);
    ret = rknn_set_io_mem(ctx, app_ctx->input_mems[0], &input_attrs[0]);
    if (ret < 0) { printf("[FaceNet] set input mem fail\n"); return -1; }

    // --- Zero-copy 输出内存 ---
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
        app_ctx->output_mems[i] = rknn_create_mem(ctx, output_attrs[i].size_with_stride);
        ret = rknn_set_io_mem(ctx, app_ctx->output_mems[i], &output_attrs[i]);
        if (ret < 0) { printf("[FaceNet] set output mem[%d] fail\n", i); return -1; }
    }

    app_ctx->rknn_ctx  = ctx;
    app_ctx->io_num    = io_num;
    app_ctx->is_quant  = (output_attrs[0].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC);

    app_ctx->input_attrs  = (rknn_tensor_attr *)malloc(io_num.n_input  * sizeof(rknn_tensor_attr));
    app_ctx->output_attrs = (rknn_tensor_attr *)malloc(io_num.n_output * sizeof(rknn_tensor_attr));
    memcpy(app_ctx->input_attrs,  input_attrs,  io_num.n_input  * sizeof(rknn_tensor_attr));
    memcpy(app_ctx->output_attrs, output_attrs, io_num.n_output * sizeof(rknn_tensor_attr));

    // 解析宽高（NHWC：dims = [N,H,W,C]）
    app_ctx->model_height  = input_attrs[0].dims[1];
    app_ctx->model_width   = input_attrs[0].dims[2];
    app_ctx->model_channel = input_attrs[0].dims[3];

    printf("[FaceNet] ready  H=%d W=%d C=%d  quant=%d\n",
           app_ctx->model_height, app_ctx->model_width,
           app_ctx->model_channel, app_ctx->is_quant);
    return 0;
}

// =============================================================================
// 释放模型资源
// =============================================================================
int release_facenet_model(rknn_app_context_t *app_ctx)
{
    // 先销毁 IO 内存，再销毁上下文
    for (int i = 0; i < (int)app_ctx->io_num.n_input; i++) {
        if (app_ctx->input_mems[i]) {
            rknn_destroy_mem(app_ctx->rknn_ctx, app_ctx->input_mems[i]);
            app_ctx->input_mems[i] = nullptr;
        }
    }
    for (int i = 0; i < (int)app_ctx->io_num.n_output; i++) {
        if (app_ctx->output_mems[i]) {
            rknn_destroy_mem(app_ctx->rknn_ctx, app_ctx->output_mems[i]);
            app_ctx->output_mems[i] = nullptr;
        }
    }
    if (app_ctx->net_mem) {
        rknn_destroy_mem(app_ctx->rknn_ctx, app_ctx->net_mem);
        app_ctx->net_mem = nullptr;
    }
    free(app_ctx->input_attrs);  app_ctx->input_attrs  = nullptr;
    free(app_ctx->output_attrs); app_ctx->output_attrs = nullptr;

    if (app_ctx->rknn_ctx) {
        rknn_destroy(app_ctx->rknn_ctx);
        app_ctx->rknn_ctx = 0;
    }
    return 0;
}

// =============================================================================
// 图像预处理：letterbox（保持宽高比，填黑边）
// =============================================================================
void letterbox_to_mat(const cv::Mat &src, cv::Mat &dst, image_transform_t *transform)
{
    if (src.empty() || dst.empty()) return;

    int dw = dst.cols, dh = dst.rows;
    float scale = std::min((float)dw / src.cols, (float)dh / src.rows);
    int rw = (int)(src.cols * scale);
    int rh = (int)(src.rows * scale);
    int lpad = (dw - rw) / 2;
    int tpad = (dh - rh) / 2;

    // 清零（黑色填充）
    dst.setTo(cv::Scalar(0, 0, 0));
    cv::Mat roi = dst(cv::Rect(lpad, tpad, rw, rh));
    cv::resize(src, roi, cv::Size(rw, rh), 0, 0, cv::INTER_LINEAR);

    if (transform) {
        transform->src_w = src.cols;
        transform->src_h = src.rows;
        transform->dst_w = dst.cols;
        transform->dst_h = dst.rows;
        transform->resized_w = rw;
        transform->resized_h = rh;
        transform->pad_left = lpad;
        transform->pad_top = tpad;
        transform->scale = scale;
    }
}

void letterbox_to_buf(const cv::Mat &src, unsigned char *dst_buf, int dst_w, int dst_h,
                      image_transform_t *transform)
{
    cv::Mat wrapper(dst_h, dst_w, CV_8UC3, dst_buf);
    letterbox_to_mat(src, wrapper, transform);
}

// =============================================================================
// 反量化：int8 → float
// =============================================================================
static inline float deqnt_affine_to_f32(int8_t qnt, int32_t zp, float scale)
{
    return ((float)qnt - (float)zp) * scale;
}

// =============================================================================
// 输出层 dequant + L2 归一化 → out_fp32[128]
// =============================================================================
void output_normalization(rknn_app_context_t *app_ctx,
                          uint8_t *output, float *out_fp32)
{
    int32_t zp    = app_ctx->output_attrs[0].zp;
    float   scale = app_ctx->output_attrs[0].scale;

    for (int i = 0; i < FACENET_FEAT_DIM; i++)
        out_fp32[i] = deqnt_affine_to_f32((int8_t)output[i], zp, scale);

    l2_normalize(out_fp32);
}

// =============================================================================
// L2 归一化（原地）
// =============================================================================
void l2_normalize(float *feat, int dim)
{
    float sum = 0.f;
    for (int i = 0; i < dim; i++) sum += feat[i] * feat[i];
    float norm = sqrtf(sum);
    if (norm < 1e-7f) return;
    for (int i = 0; i < dim; i++) feat[i] /= norm;
}

// =============================================================================
// 欧氏距离（两向量均已L2归一化时等价于 sqrt(2-2*cos_sim)）
// =============================================================================
float get_euclidean_distance(const float *a, const float *b, int dim)
{
    float sum = 0.f;
    for (int i = 0; i < dim; i++) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sqrtf(sum);
}

// =============================================================================
// 余弦相似度（L2归一化后直接点积）—— 相似度越高值越接近1
// =============================================================================
float get_cosine_similarity(const float *a, const float *b, int dim)
{
    float dot = 0.f;
    for (int i = 0; i < dim; i++) dot += a[i] * b[i];
    return dot;  // 已归一化，无需除以模长
}

// =============================================================================
// 特征提取（封装推理流程）
// =============================================================================
void extract_face_feature(rknn_app_context_t *facenet_ctx,
                           cv::Mat face_roi, float *out_fp32)
{
    int h = facenet_ctx->model_height;
    int w = facenet_ctx->model_width;
    cv::Mat input(h, w, CV_8UC3, facenet_ctx->input_mems[0]->virt_addr);
    letterbox_to_mat(face_roi, input);

    if (rknn_run(facenet_ctx->rknn_ctx, nullptr) < 0) {
        printf("[FaceNet] rknn_run failed\n");
        memset(out_fp32, 0, FACENET_FEAT_DIM * sizeof(float));
        return;
    }
    uint8_t *raw = (uint8_t *)(facenet_ctx->output_mems[0]->virt_addr);
    output_normalization(facenet_ctx, raw, out_fp32);
}

// =============================================================================
// 人脸数据库加载
// 格式（每行）：<name> <worker_id> <permission(0/1)> <img_path1> [img_path2 ...]
// 多张图像的特征向量取均值后重新L2归一化，提升泛化性
// =============================================================================
int load_face_db(const char *db_path,
                 rknn_app_context_t *retina_ctx,
                 rknn_app_context_t *facenet_ctx)
{
    g_face_db.clear();
    FILE *fp = fopen(db_path, "r");
    if (!fp) { printf("[DB] Cannot open %s\n", db_path); return 0; }

    // 解析 db_path 所在目录，用于将相对图片路径解析为绝对路径
    char db_dir[512] = ".";
    const char *last_slash = strrchr(db_path, '/');
    if (last_slash) {
        size_t len = (size_t)(last_slash - db_path);
        if (len < sizeof(db_dir)) {
            strncpy(db_dir, db_path, len);
            db_dir[len] = '\0';
        }
    }

    char line[1024];
    std::unordered_map<std::string, size_t> face_index;
    std::vector<std::string> image_paths;

    while (fgets(line, sizeof(line), fp)) {
        if (line[0] == '#' || line[0] == '\n') continue;

        char line_copy[1024];
        strncpy(line_copy, line, sizeof(line_copy) - 1);
        line_copy[sizeof(line_copy) - 1] = '\0';
        
        char name[64];
        int worker_id = 0;
        int permission = 0;
        
        // 解析基本信息
        char *ctx_ptr = nullptr;
        char *tok = strtok_r(line_copy, " \t\n\r", &ctx_ptr);
        if (!tok) continue;
        strncpy(name, tok, sizeof(name) - 1);
        name[sizeof(name) - 1] = '\0';
        
        tok = strtok_r(nullptr, " \t\n\r", &ctx_ptr);
        if (tok) worker_id = atoi(tok);
        
        tok = strtok_r(nullptr, " \t\n\r", &ctx_ptr);
        if (tok) permission = atoi(tok);

        image_paths.clear();
        while ((tok = strtok_r(nullptr, " \t\n\r", &ctx_ptr)) != nullptr) {
            resolve_face_token_paths(db_dir, tok, image_paths);
        }

        if (image_paths.empty()) {
            printf("[DB] Skip %-16s no valid jpg/png samples\n", name);
            continue;
        }

        FaceEntry *entry = nullptr;
        auto it = face_index.find(name);
        if (it == face_index.end()) {
            FaceEntry new_entry;
            new_entry.name = name;
            new_entry.worker_id = worker_id;
            new_entry.has_permission = (permission != 0);
            memset(new_entry.feature, 0, sizeof(new_entry.feature));
            new_entry.sample_count = 0;
            g_face_db.push_back(new_entry);
            face_index[name] = g_face_db.size() - 1;
            entry = &g_face_db.back();
        } else {
            entry = &g_face_db[it->second];
        }

        cv::Mat img_bgr;
        cv::Mat aligned_face;
        int loaded_count_before = entry->sample_count;
        for (const auto &img_path : image_paths) {
            if (!decode_face_image(img_path, img_bgr)) continue;

            float feat[FACENET_FEAT_DIM];
            if (!detect_and_align_face(retina_ctx, img_bgr, aligned_face)) {
                printf("[DB] Skip (no aligned face): %s\n", img_path.c_str());
                img_bgr.release();
                continue;
            }

            extract_face_feature(facenet_ctx, aligned_face, feat);
            aligned_face.release();
            accumulate_face_feature(*entry, feat);
            img_bgr.release();
        }

        if (entry->sample_count == loaded_count_before) {
            if (loaded_count_before == 0) {
                g_face_db.pop_back();
                face_index.erase(name);
            }
            printf("[DB] Skip %-16s all samples failed\n", name);
            continue;
        }
    }
    fclose(fp);

    for (auto it = g_face_db.begin(); it != g_face_db.end();) {
        if (it->sample_count <= 0) {
            it = g_face_db.erase(it);
            continue;
        }
        l2_normalize(it->feature);
        printf("[DB] Loaded  %-16s  id=%-4d  perm=%d  samples=%d\n",
               it->name.c_str(), it->worker_id, (int)it->has_permission, it->sample_count);
        ++it;
    }

    printf("[DB] Total entries: %d\n", (int)g_face_db.size());
    return (int)g_face_db.size();
}

// =============================================================================
// 人脸匹配
// 策略：余弦相似度最大者（等价于L2距离最小）
// 同时要求距离 < FACE_RECOG_THRESHOLD
// =============================================================================
const FaceEntry *match_face(const float *query, float *out_dist)
{
    if (g_face_db.empty()) {
        if (out_dist) *out_dist = -1.f;
        return nullptr;
    }

    float best_dist = 9999.f;
    float second_best_dist = 9999.f;
    const FaceEntry *best = nullptr;

    for (const auto &e : g_face_db) {
        float d = get_euclidean_distance(query, e.feature);
        if (d < best_dist) {
            second_best_dist = best_dist;
            best_dist = d;
            best      = &e;
        } else if (d < second_best_dist) {
            second_best_dist = d;
        }
    }
    if (out_dist) *out_dist = best_dist;

    if (!best || best_dist >= FACE_RECOG_THRESHOLD) return nullptr;

    if (second_best_dist < 9999.f &&
        (second_best_dist - best_dist) < FACE_RECOG_MARGIN) {
        return nullptr;
    }

    return best;
}

// =============================================================================
// 在线注册新人脸
// =============================================================================
bool register_face(const std::string &name, int worker_id, bool has_permission,
                   rknn_app_context_t *facenet_ctx, cv::Mat face_roi,
                   const char *db_path)
{

    float feat[FACENET_FEAT_DIM];
    extract_face_feature(facenet_ctx, face_roi, feat);

    // 检查是否已存在同名条目，是则融合特征
    for (auto &e : g_face_db) {
        if (e.name == name) {
            // 增量均值更新：new_mean = old_mean + (feat - old_mean) / new_count
            e.sample_count++;
            for (int i = 0; i < FACENET_FEAT_DIM; i++)
                e.feature[i] += (feat[i] - e.feature[i]) / e.sample_count;
            l2_normalize(e.feature);
            printf("[Reg] Updated %s (%d samples)\n", name.c_str(), e.sample_count);
            goto save_db;
        }
    }
    {
        FaceEntry entry;
        entry.name           = name;
        entry.worker_id      = worker_id;
        entry.has_permission = has_permission;
        memcpy(entry.feature, feat, sizeof(feat));
        entry.sample_count = 1;
        g_face_db.push_back(entry);
        printf("[Reg] New entry: %s id=%d perm=%d\n", name.c_str(), worker_id, (int)has_permission);
    }

save_db:
    // 追加写入数据库文件（格式与加载格式兼容）
    if (db_path) {
        FILE *fp = fopen(db_path, "a");
        if (fp) {
            // 注意：在线注册只写 name/id/perm，图像路径留空（用 - 占位）
            fprintf(fp, "%s %d %d -\n", name.c_str(), worker_id, (int)has_permission);
            fclose(fp);
        }
    }
    return true;
}

// =============================================================================
// 考勤记录（含冷却时间防重复）
// =============================================================================
bool record_attendance(const FaceEntry *entry)
{
    if (!entry) return false;
    time_t now = time(nullptr);

    auto it = g_last_checkin.find(entry->worker_id);
    if (it != g_last_checkin.end()) {
        if (difftime(now, it->second) < ATTENDANCE_COOLDOWN_S) {
            // 冷却期内，不重复打卡
            return false;
        }
    }

    AttendanceRecord rec;
    rec.name       = entry->name;
    rec.worker_id  = entry->worker_id;
    rec.timestamp  = now;
    rec.is_checkin = true;  // 简化：只做签入；可扩展为奇偶切换

    g_attendance_log.push_back(rec);
    g_last_checkin[entry->worker_id] = now;

    char buf[64];
    strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", localtime(&now));
    printf("[ATT] %-16s id=%-4d  %s\n", entry->name.c_str(), entry->worker_id, buf);
    return true;
}

void save_attendance_log(const char *log_path)
{
    if (!log_path) return;
    FILE *fp = fopen(log_path, "a");
    if (!fp) return;
    for (const auto &r : g_attendance_log) {
        char buf[64];
        strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", localtime(&r.timestamp));
        fprintf(fp, "%s,%d,%s,%s\n",
                r.name.c_str(), r.worker_id,
                buf, r.is_checkin ? "IN" : "OUT");
    }
    fclose(fp);
    g_attendance_log.clear();  // 写入后清空，避免重复写
}

const std::vector<AttendanceRecord>& get_attendance_log()
{
    return g_attendance_log;
}

std::vector<FaceEntry>& get_face_db()
{
    return g_face_db;
}
