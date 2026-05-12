#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int predicted_class;
    float drone_prob;
    float no_drone_prob;
} drone_result_t;

void drone_postprocess_from_logits(const float logits[2], drone_result_t *result);

uint8_t drone_update_stable_flag(
    uint8_t current_flag,
    uint8_t current_count,
    float drone_prob,
    float threshold,
    uint8_t required_frames,
    uint8_t *updated_count
);

#ifdef __cplusplus
}
#endif

