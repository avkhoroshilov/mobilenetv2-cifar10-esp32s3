// Experimental target harness. This source is not evidence of a successful run.
// Embed test data with --export_test_values=True in ESP-PPQ before building.
#include <algorithm>
#include <cstdio>
#include <vector>
#include "dl_model_base.hpp"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_err.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

extern const uint8_t model_espdl[] asm("_binary_model_espdl_start");

template<typename T> static int top1(dl::TensorBase *output) {
    T *scores=output->get_element_ptr<T>();
    return int(std::max_element(scores,scores+10)-scores);
}

static void print_class(dl::Model &model) {
    const char *names[]={"airplane","automobile","bird","cat","deer",
                         "dog","frog","horse","ship","truck"};
    auto *output=model.get_output();
    if (!output || output->get_size()<10) return;
    int predicted=-1;
    if (output->get_dtype()==dl::DATA_TYPE_INT8) predicted=top1<int8_t>(output);
    else if (output->get_dtype()==dl::DATA_TYPE_INT16) predicted=top1<int16_t>(output);
    else if (output->get_dtype()==dl::DATA_TYPE_FLOAT) predicted=top1<float>(output);
    if (predicted>=0) printf("{\"predicted_class\":%d,\"class_name\":\"%s\"}\n",predicted,names[predicted]);
}

static void print_heap(const char *phase) {
    printf("{\"phase\":\"%s\",\"free_internal_bytes\":%zu,"
           "\"free_psram_bytes\":%zu,\"minimum_free_internal_bytes\":%zu,"
           "\"minimum_free_psram_bytes\":%zu}\n", phase,
           heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
           heap_caps_get_free_size(MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT),
           heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
           heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
}

extern "C" void app_main(void) {
    print_heap("before_model");
    // Keep weights in Flash as specified in HW1. Activations use PSRAM first.
    dl::Model model(reinterpret_cast<const char *>(model_espdl),
                    fbs::MODEL_LOCATION_IN_FLASH_RODATA, 0,
                    dl::MEMORY_MANAGER_GREEDY, nullptr, false);
    if (!model.is_built()) {
        printf("HW2_MODEL_BUILD_FAILED\n");
        return;
    }
    print_heap("after_model");
    // test() fills the input from the embedded control image and checks the output.
    // It checks backend equivalence on one image, not CIFAR-10 test accuracy.
    ESP_ERROR_CHECK(model.test());
    printf("HW2_MODEL_TEST_PASSED\n");
    print_class(model);
    model.profile_memory();
    for (int i=0; i<5; ++i) {
        model.run(dl::RUNTIME_MODE_SINGLE_CORE);
        vTaskDelay(1);
    }
    std::vector<int64_t> us;
    for (int i=0; i<30; ++i) {
        int64_t start=esp_timer_get_time();
        model.run(dl::RUNTIME_MODE_SINGLE_CORE);
        int64_t elapsed=esp_timer_get_time()-start;
        us.push_back(elapsed);
        printf("{\"iteration\":%d,\"inference_us\":%lld}\n",i,(long long)elapsed);
        vTaskDelay(1);
    }
    std::sort(us.begin(), us.end());
    // Nearest-rank percentiles. Simulator time is not measured silicon latency.
    printf("{\"target\":\"esp32s3_simulator\",\"samples\":30,"
           "\"p50_us\":%lld,\"p95_us\":%lld,\"threads\":1}\n",
           (long long)us[14],(long long)us[28]);
    print_heap("after_inference");
    printf("HW2_DONE\n");
}
