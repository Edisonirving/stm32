#include "drone_preprocess.h"

static const float k_mean[3] = {0.485f, 0.456f, 0.406f};
static const float k_std[3] = {0.229f, 0.224f, 0.225f};

void drone_preprocess_rgb888_to_chw_f32(
    const uint8_t *rgb_image,
    size_t width,
    size_t height,
    float *out_chw
) {
    size_t x;
    size_t y;

    for (y = 0; y < DRONE_INPUT_HEIGHT; ++y) {
        const size_t src_y = (y * height) / DRONE_INPUT_HEIGHT;
        for (x = 0; x < DRONE_INPUT_WIDTH; ++x) {
            const size_t src_x = (x * width) / DRONE_INPUT_WIDTH;
            const size_t src_idx = (src_y * width + src_x) * 3U;
            const size_t dst_idx = y * DRONE_INPUT_WIDTH + x;

            float r = (float)rgb_image[src_idx + 0U] / 255.0f;
            float g = (float)rgb_image[src_idx + 1U] / 255.0f;
            float b = (float)rgb_image[src_idx + 2U] / 255.0f;

            out_chw[(0U * DRONE_INPUT_HEIGHT * DRONE_INPUT_WIDTH) + dst_idx] = (r - k_mean[0]) / k_std[0];
            out_chw[(1U * DRONE_INPUT_HEIGHT * DRONE_INPUT_WIDTH) + dst_idx] = (g - k_mean[1]) / k_std[1];
            out_chw[(2U * DRONE_INPUT_HEIGHT * DRONE_INPUT_WIDTH) + dst_idx] = (b - k_mean[2]) / k_std[2];
        }
    }
}

