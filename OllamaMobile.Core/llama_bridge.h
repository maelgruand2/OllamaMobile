#pragma once
#include <cstdint>

#if defined(_WIN32) || defined(_WIN64)
#if defined(OLLAMAMOBILECORE_EXPORTS)
#define BRIDGE_API __declspec(dllexport)
#else
#define BRIDGE_API __declspec(dllimport)
#endif
#else
#define BRIDGE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

    typedef void* LlamaHandle;
    typedef void (*TokenCallback)(const char* token, void* user_data);

    BRIDGE_API LlamaHandle llama_bridge_init(const char* model_path, int32_t n_ctx, int32_t n_threads);
    BRIDGE_API int32_t llama_bridge_generate(LlamaHandle handle, const char* prompt, TokenCallback cb, void* user_data);
    BRIDGE_API void llama_bridge_free(LlamaHandle handle);

#ifdef __cplusplus
}
#endif