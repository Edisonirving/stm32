#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DRONE_INPUT_WIDTH 224
#define DRONE_INPUT_HEIGHT 224
#define DRONE_INPUT_CHANNELS 3
#define DRONE_INPUT_FLOAT_COUNT (DRONE_INPUT_WIDTH * DRONE_INPUT_HEIGHT * DRONE_INPUT_CHANNELS)

void drone_preprocess_rgb888_to_chw_f32(
    const uint8_t *rgb_image,
    size_t width,
    size_t height,
    float *out_chw
);

#ifdef __cplusplus
}
#endif

