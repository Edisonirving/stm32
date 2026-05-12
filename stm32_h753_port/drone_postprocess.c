#include "drone_postprocess.h"

#include <math.h>

static float fast_exp(float x) {
    return expf(x);
}

void drone_postprocess_from_logits(const float logits[2], drone_result_t *result) {
    float max_logit = logits[0] > logits[1] ? logits[0] : logits[1];
    float e0 = fast_exp(logits[0] - max_logit);
    float e1 = fast_exp(logits[1] - max_logit);
    float sum = e0 + e1;

    result->drone_prob = e0 / sum;
    result->no_drone_prob = e1 / sum;
    result->predicted_class = (result->drone_prob >= result->no_drone_prob) ? 0 : 1;
}

uint8_t drone_update_stable_flag(
    uint8_t current_flag,
    uint8_t current_count,
    float drone_prob,
    float threshold,
    uint8_t required_frames,
    uint8_t *updated_count
) {
    uint8_t next_flag = current_flag;
    uint8_t count = current_count;

    if (drone_prob >= threshold) {
        if (count < 255U) {
            count++;
        }
        if (count >= required_frames) {
            next_flag = 1U;
        }
    } else {
        count = 0U;
        next_flag = 0U;
    }

    *updated_count = count;
    return next_flag;
}

