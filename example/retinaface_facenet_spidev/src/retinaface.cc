// =============================================================================
// retinaface.cc  —  RetinaFace 人脸检测 + 双模型联合初始化
// Platform : Luckfox Pico Pro Max (RV1106)
// =============================================================================
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "retinaface_facenet.h"
#include "rknn_box_priors.h"

// USE_RKNN_MEM_SHARE=1：两个模型共享最大那块内部内存，节省SRAM
// Pro Max 有更多内存，可按需开启
#define USE_RKNN_MEM_SHARE 1

// =============================================================================
// 工具函数
// =============================================================================
static inline int clamp_i(int x, int lo, int hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}

static void cleanup_rknn_context(rknn_app_context_t *app_ctx)
{
    if (!app_ctx) return;
    for (int i = 0; i < RKNN_MAX_IO; ++i) {
        if (app_ctx->input_mems[i] && app_ctx->rknn_ctx) {
            rknn_destroy_mem(app_ctx->rknn_ctx, app_ctx->input_mems[i]);
            app_ctx->input_mems[i] = nullptr;
        }
        if (app_ctx->output_mems[i] && app_ctx->rknn_ctx) {
            rknn_destroy_mem(app_ctx->rknn_ctx, app_ctx->output_mems[i]);
            app_ctx->output_mems[i] = nullptr;
        }
    }
    if (app_ctx->net_mem && app_ctx->rknn_ctx) {
        rknn_destroy_mem(app_ctx->rknn_ctx, app_ctx->net_mem);
        app_ctx->net_mem = nullptr;
    }
    if (app_ctx->max_mem && app_ctx->rknn_ctx) {
        rknn_destroy_mem(app_ctx->rknn_ctx, app_ctx->max_mem);
        app_ctx->max_mem = nullptr;
    }
    free(app_ctx->input_attrs);
    free(app_ctx->output_attrs);
    app_ctx->input_attrs = nullptr;
    app_ctx->output_attrs = nullptr;
    if (app_ctx->rknn_ctx) {
        rknn_destroy(app_ctx->rknn_ctx);
        app_ctx->rknn_ctx = 0;
    }
}

static void dump_tensor_attr(const char *tag, rknn_tensor_attr *attr)
{
    printf("  [%s] index=%d name=%s dims=[%d,%d,%d,%d] fmt=%s type=%s qnt=%s zp=%d scale=%f\n",
           tag, attr->index, attr->name,
           attr->dims[0], attr->dims[1], attr->dims[2], attr->dims[3],
           get_format_string(attr->fmt),
           get_type_string(attr->type),
           get_qnt_type_string(attr->qnt_type),
           attr->zp, attr->scale);
}

// 通用：为一个 rknn_context 查询并设置 zero-copy IO 内存
static int setup_rknn_io_mem(rknn_context ctx,
                              rknn_app_context_t *app_ctx,
                              const char *model_tag)
{
    rknn_input_output_num io_num;
    int ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC) { printf("[%s] query io_num fail\n", model_tag); return -1; }
    if (io_num.n_input > RKNN_MAX_IO || io_num.n_output > RKNN_MAX_IO) {
        printf("[%s] io count overflow input=%u output=%u\n",
               model_tag, io_num.n_input, io_num.n_output);
        return -1;
    }
    printf("[%s] inputs=%d outputs=%d\n", model_tag, io_num.n_input, io_num.n_output);

    // 输入属性
    rknn_tensor_attr input_attrs[io_num.n_input];
    memset(input_attrs, 0, sizeof(input_attrs));
    for (uint32_t i = 0; i < io_num.n_input; i++) {
        input_attrs[i].index = i;
        rknn_query(ctx, RKNN_QUERY_NATIVE_INPUT_ATTR, &input_attrs[i], sizeof(rknn_tensor_attr));
        dump_tensor_attr(model_tag, &input_attrs[i]);
    }

    // 输出属性
    rknn_tensor_attr output_attrs[io_num.n_output];
    memset(output_attrs, 0, sizeof(output_attrs));
    for (uint32_t i = 0; i < io_num.n_output; i++) {
        output_attrs[i].index = i;
        rknn_query(ctx, RKNN_QUERY_NATIVE_NHWC_OUTPUT_ATTR, &output_attrs[i], sizeof(rknn_tensor_attr));
        dump_tensor_attr(model_tag, &output_attrs[i]);
    }

    // 输入 zero-copy 内存（UINT8 NHWC）
    input_attrs[0].type = RKNN_TENSOR_UINT8;
    input_attrs[0].fmt  = RKNN_TENSOR_NHWC;
    app_ctx->input_mems[0] = rknn_create_mem(ctx, input_attrs[0].size_with_stride);
    if (!app_ctx->input_mems[0]) { printf("[%s] create input mem fail\n", model_tag); return -1; }
    ret = rknn_set_io_mem(ctx, app_ctx->input_mems[0], &input_attrs[0]);
    if (ret < 0) { printf("[%s] set input mem fail\n", model_tag); return -1; }

    // 输出 zero-copy 内存
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
        app_ctx->output_mems[i] = rknn_create_mem(ctx, output_attrs[i].size_with_stride);
        if (!app_ctx->output_mems[i]) {
            printf("[%s] create output mem[%d] fail\n", model_tag, i);
            return -1;
        }
        ret = rknn_set_io_mem(ctx, app_ctx->output_mems[i], &output_attrs[i]);
        if (ret < 0) { printf("[%s] set output mem[%d] fail\n", model_tag, i); return -1; }
    }

    app_ctx->rknn_ctx  = ctx;
    app_ctx->io_num    = io_num;
    app_ctx->is_quant  = (output_attrs[0].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC);

    app_ctx->input_attrs  = (rknn_tensor_attr *)malloc(io_num.n_input  * sizeof(rknn_tensor_attr));
    app_ctx->output_attrs = (rknn_tensor_attr *)malloc(io_num.n_output * sizeof(rknn_tensor_attr));
    memcpy(app_ctx->input_attrs,  input_attrs,  io_num.n_input  * sizeof(rknn_tensor_attr));
    memcpy(app_ctx->output_attrs, output_attrs, io_num.n_output * sizeof(rknn_tensor_attr));

    // 解析模型尺寸（NHWC）
    app_ctx->model_height  = input_attrs[0].dims[1];
    app_ctx->model_width   = input_attrs[0].dims[2];
    app_ctx->model_channel = input_attrs[0].dims[3];

    return 0;
}

// =============================================================================
// 双模型联合初始化（支持 MEM_SHARE）
// =============================================================================
int init_retinaface_facenet_model(const char *retina_path,
                                  const char *facenet_path,
                                  rknn_app_context_t *retina_ctx,
                                  rknn_app_context_t *facenet_ctx)
{
    int ret;
    rknn_context ctx_retina  = 0;
    rknn_context ctx_facenet = 0;

#if USE_RKNN_MEM_SHARE
    // ----------------------------------------------------------------
    // MEM_SHARE：两模型共用一块最大内部内存，交替推理时节省SRAM
    // ----------------------------------------------------------------
    ret = rknn_init(&ctx_retina,  (char *)retina_path,  0, RKNN_FLAG_MEM_ALLOC_OUTSIDE, NULL);
    if (ret < 0) { printf("[Init] retina rknn_init fail\n"); return -1; }
    retina_ctx->rknn_ctx = ctx_retina;
    ret = rknn_init(&ctx_facenet, (char *)facenet_path, 0, RKNN_FLAG_MEM_ALLOC_OUTSIDE, NULL);
    if (ret < 0) {
        printf("[Init] facenet rknn_init fail\n");
        rknn_destroy(ctx_retina);
        retina_ctx->rknn_ctx = 0;
        return -1;
    }
    facenet_ctx->rknn_ctx = ctx_facenet;

    rknn_mem_size ms_retina, ms_facenet;
    rknn_query(ctx_retina,  RKNN_QUERY_MEM_SIZE, &ms_retina,  sizeof(ms_retina));
    rknn_query(ctx_facenet, RKNN_QUERY_MEM_SIZE, &ms_facenet, sizeof(ms_facenet));

    uint32_t shared_size = (ms_retina.total_internal_size > ms_facenet.total_internal_size)
                           ? ms_retina.total_internal_size : ms_facenet.total_internal_size;
    printf("[Init] MEM_SHARE size=%u bytes\n", shared_size);

    // 分配最大内存块（挂在 retina 上）
    retina_ctx->max_mem = rknn_create_mem(ctx_retina, shared_size);
    if (!retina_ctx->max_mem) {
        printf("[Init] shared mem alloc fail\n");
        rknn_destroy(ctx_facenet);
        rknn_destroy(ctx_retina);
        return -1;
    }

    retina_ctx->net_mem = rknn_create_mem_from_fd(
        ctx_retina,
        retina_ctx->max_mem->fd,
        retina_ctx->max_mem->virt_addr,
        ms_retina.total_internal_size, 0);
    if (!retina_ctx->net_mem) {
        printf("[Init] retina net_mem create fail\n");
        cleanup_rknn_context(retina_ctx);
        rknn_destroy(ctx_facenet);
        return -1;
    }
    rknn_set_internal_mem(ctx_retina, retina_ctx->net_mem);

    facenet_ctx->net_mem = rknn_create_mem_from_fd(
        ctx_facenet,
        retina_ctx->max_mem->fd,
        retina_ctx->max_mem->virt_addr,   // 从同一块起始复用
        ms_facenet.total_internal_size, 0);
    if (!facenet_ctx->net_mem) {
        printf("[Init] facenet net_mem create fail\n");
        cleanup_rknn_context(retina_ctx);
        rknn_destroy(ctx_facenet);
        return -1;
    }
    rknn_set_internal_mem(ctx_facenet, facenet_ctx->net_mem);

#else
    // ----------------------------------------------------------------
    // 独立内存（调试/兼容模式）
    // ----------------------------------------------------------------
    ret = rknn_init(&ctx_retina,  (char *)retina_path,  0, 0, NULL);
    if (ret < 0) { printf("[Init] retina rknn_init fail\n"); return -1; }
    retina_ctx->rknn_ctx = ctx_retina;
    ret = rknn_init(&ctx_facenet, (char *)facenet_path, 0, 0, NULL);
    if (ret < 0) {
        printf("[Init] facenet rknn_init fail\n");
        rknn_destroy(ctx_retina);
        retina_ctx->rknn_ctx = 0;
        return -1;
    }
    facenet_ctx->rknn_ctx = ctx_facenet;
#endif

    // 配置 IO 内存
    if (setup_rknn_io_mem(ctx_retina,  retina_ctx,  "RetinaFace") < 0) {
        cleanup_rknn_context(retina_ctx);
        cleanup_rknn_context(facenet_ctx);
        return -1;
    }
    if (setup_rknn_io_mem(ctx_facenet, facenet_ctx, "FaceNet") < 0) {
        cleanup_rknn_context(facenet_ctx);
        cleanup_rknn_context(retina_ctx);
        return -1;
    }

    printf("[Init] Both models ready.\n");
    return 0;
}

// =============================================================================
// 释放 RetinaFace 模型（含 max_mem）
// =============================================================================
int release_retinaface_model(rknn_app_context_t *app_ctx)
{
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
    if (app_ctx->max_mem) {
        rknn_destroy_mem(app_ctx->rknn_ctx, app_ctx->max_mem);
        app_ctx->max_mem = nullptr;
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
// NMS 相关工具
// =============================================================================
static float calc_iou(float x0, float y0, float x1, float y1,
                      float x2, float y2, float x3, float y3)
{
    float w = fmaxf(0.f, fminf(x1, x3) - fmaxf(x0, x2) + 1.f);
    float h = fmaxf(0.f, fminf(y1, y3) - fmaxf(y0, y2) + 1.f);
    float inter = w * h;
    float uni = (x1-x0+1)*(y1-y0+1) + (x3-x2+1)*(y3-y2+1) - inter;
    return (uni <= 0.f) ? 0.f : inter / uni;
}

// 快速降序排列（按 scores 值）
static int qsort_desc(float *scores, int left, int right, int *indices)
{
    int low = left, high = right;
    float pivot = scores[left];
    int   pidx  = indices[left];
    while (low < high) {
        while (low < high && scores[high] <= pivot) high--;
        scores[low] = scores[high]; indices[low] = indices[high];
        while (low < high && scores[low]  >= pivot) low++;
        scores[high] = scores[low]; indices[high] = indices[low];
    }
    scores[low] = pivot; indices[low] = pidx;
    if (left  < low-1) qsort_desc(scores, left,   low-1, indices);
    if (low+1 < right) qsort_desc(scores, low+1,  right, indices);
    return low;
}

static void nms(int count, float *locs, int *order, float thresh)
{
    for (int i = 0; i < count; i++) {
        if (order[i] == -1) continue;
        int n = order[i];
        for (int j = i+1; j < count; j++) {
            int m = order[j];
            if (m == -1) continue;
            float iou = calc_iou(locs[n*4+0], locs[n*4+1], locs[n*4+2], locs[n*4+3],
                                 locs[m*4+0], locs[m*4+1], locs[m*4+2], locs[m*4+3]);
            if (iou > thresh) order[j] = -1;
        }
    }
}

static inline float deqnt_f32(int8_t q, int32_t zp, float sc)
{
    return ((float)q - (float)zp) * sc;
}

// =============================================================================
// RetinaFace 推理
// =============================================================================
int inference_retinaface_model(rknn_app_context_t *app_ctx,
                                object_detect_result_list *od_results)
{
    od_results->count = 0;
    int ret = rknn_run(app_ctx->rknn_ctx, nullptr);
    if (ret < 0) { printf("[Retina] rknn_run fail ret=%d\n", ret); return -1; }

    // 输出：[0]=location [1]=scores [2]=landms
    uint8_t *location = (uint8_t *)(app_ctx->output_mems[0]->virt_addr);
    uint8_t *scores   = (uint8_t *)(app_ctx->output_mems[1]->virt_addr);
    uint8_t *landms   = (uint8_t *)(app_ctx->output_mems[2]->virt_addr);

    const float (*prior)[4] = BOX_PRIORS_640;
    const int   NUM_PRIORS  = 16800;
    const float VARIANCES[2] = {0.1f, 0.2f};
    const float CONF_THRESH  = 0.55f;   // 适度提高，减少误检
    const float NMS_THRESH   = 0.30f;   // 略紧，减少重叠框

    int   loc_zp  = app_ctx->output_attrs[0].zp;
    float loc_sc  = app_ctx->output_attrs[0].scale;
    int   scr_zp  = app_ctx->output_attrs[1].zp;
    float scr_sc  = app_ctx->output_attrs[1].scale;
    int   lnd_zp  = app_ctx->output_attrs[2].zp;
    float lnd_sc  = app_ctx->output_attrs[2].scale;

    // 静态缓冲：避免每帧在栈上分配 ~800KB（RV1106 栈空间有限，会导致OOM）
    // 单线程推理，static 安全
    static float loc_fp32[NUM_PRIORS * 4];
    static float lnd_fp32[NUM_PRIORS * 10];
    static float props[NUM_PRIORS];
    static int   fidx[NUM_PRIORS];
    memset(props, 0, NUM_PRIORS * sizeof(float));
    memset(fidx,  0, NUM_PRIORS * sizeof(int));

    int valid = 0;
    for (int i = 0; i < NUM_PRIORS; i++) {
        float sc = deqnt_f32(scores[i*2+1], scr_zp, scr_sc);
        if (sc < CONF_THRESH) continue;

        fidx[valid] = i;
        props[valid] = sc;

        // 解码 box
        uint8_t *b = location + i*4;
        float bx = deqnt_f32(b[0], loc_zp, loc_sc) * VARIANCES[0] * prior[i][2] + prior[i][0];
        float by = deqnt_f32(b[1], loc_zp, loc_sc) * VARIANCES[0] * prior[i][3] + prior[i][1];
        float bw = expf(deqnt_f32(b[2], loc_zp, loc_sc) * VARIANCES[1]) * prior[i][2];
        float bh = expf(deqnt_f32(b[3], loc_zp, loc_sc) * VARIANCES[1]) * prior[i][3];

        loc_fp32[i*4+0] = bx - bw * 0.5f;
        loc_fp32[i*4+1] = by - bh * 0.5f;
        loc_fp32[i*4+2] = bx + bw * 0.5f;
        loc_fp32[i*4+3] = by + bh * 0.5f;

        // 解码 landmarks
        for (int j = 0; j < 5; j++) {
            lnd_fp32[i*10+j*2  ] = deqnt_f32(landms[i*10+j*2  ], lnd_zp, lnd_sc) * VARIANCES[0] * prior[i][2] + prior[i][0];
            lnd_fp32[i*10+j*2+1] = deqnt_f32(landms[i*10+j*2+1], lnd_zp, lnd_sc) * VARIANCES[0] * prior[i][3] + prior[i][1];
        }
        valid++;
    }

    if (valid > 1) qsort_desc(props, 0, valid-1, fidx);
    nms(valid, loc_fp32, fidx, NMS_THRESH);

    int mw = app_ctx->model_width;
    int mh = app_ctx->model_height;
    int face_cnt = 0;

    for (int i = 0; i < valid && face_cnt < MAX_DETECT_FACES; i++) {
        if (fidx[i] == -1 || props[i] < CONF_THRESH) continue;
        int n = fidx[i];

        float x1 = loc_fp32[n*4+0] * mw;
        float y1 = loc_fp32[n*4+1] * mh;
        float x2 = loc_fp32[n*4+2] * mw;
        float y2 = loc_fp32[n*4+3] * mh;

        od_results->results[face_cnt].box.left   = clamp_i((int)x1, 0, mw);
        od_results->results[face_cnt].box.top    = clamp_i((int)y1, 0, mh);
        od_results->results[face_cnt].box.right  = clamp_i((int)x2, 0, mw);
        od_results->results[face_cnt].box.bottom = clamp_i((int)y2, 0, mh);
        od_results->results[face_cnt].prop       = props[i];

        for (int j = 0; j < 5; j++) {
            od_results->results[face_cnt].point[j].x = clamp_i((int)(lnd_fp32[n*10+j*2  ]*mw), 0, mw);
            od_results->results[face_cnt].point[j].y = clamp_i((int)(lnd_fp32[n*10+j*2+1]*mh), 0, mh);
        }
        face_cnt++;
    }
    od_results->count = face_cnt;
    return 0;
}

// =============================================================================
// 坐标映射：letterbox 模型坐标 → 原图坐标
// =============================================================================
bool map_coordinates(const image_transform_t &transform, int *x, int *y)
{
    if (!x || !y || transform.scale <= 0.f ||
        transform.src_w <= 0 || transform.src_h <= 0) {
        return false;
    }

    float px = ((float)*x - transform.pad_left) / transform.scale;
    float py = ((float)*y - transform.pad_top) / transform.scale;
    *x = clamp_i((int)px, 0, transform.src_w - 1);
    *y = clamp_i((int)py, 0, transform.src_h - 1);
    return true;
}

void scale_coordinates(const cv::Size &src_space, const cv::Size &dst_space,
                       int *x, int *y)
{
    if (!x || !y || src_space.width <= 0 || src_space.height <= 0) return;
    *x = (int)((float)*x * dst_space.width / src_space.width);
    *y = (int)((float)*y * dst_space.height / src_space.height);
}
