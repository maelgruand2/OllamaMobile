#include "pch.h"
#include "llama_bridge.h"
#include "llama.h"


#include <cstring>
#include <string>
#include <mutex>

namespace {
    struct BridgeContext {
        llama_model* model = nullptr;
        llama_context* ctx = nullptr;
        llama_sampler* sampler = nullptr;
        const llama_vocab* vocab = nullptr;
        int32_t n_ctx = 0;
        int32_t n_threads = 0;
    };
} // namespace
static std::once_flag backend_once_flag;

extern "C" {

    BRIDGE_API LlamaHandle llama_bridge_init(const char* model_path, int32_t n_ctx, int32_t n_threads) {
        if (!model_path || model_path[0] == '\0') {
            return nullptr;
        }
        llama_model_params params = llama_model_default_params();
        llama_context_params ctxParams = llama_context_default_params();
        llama_sampler_chain_params defaultParams = llama_sampler_chain_default_params();

        auto* ctx = new BridgeContext();
        std::call_once(backend_once_flag, llama_backend_init);
        ctx->model = llama_model_load_from_file(model_path, params);
        if (!ctx->model) {
            delete ctx;
            return nullptr;
        }
        ctx->vocab = llama_model_get_vocab(ctx->model);
        if (!ctx->vocab) {
            llama_model_free(ctx->model);
            delete ctx;
            return nullptr;
        }
        ctxParams.n_ctx = static_cast<uint32_t>(ctx->n_ctx);
        ctxParams.n_threads = ctx->n_threads;
        ctxParams.n_threads_batch = ctx->n_threads;
        ctx->ctx = llama_init_from_model(ctx->model, ctxParams);
        if (!ctx->ctx) {
            llama_model_free(ctx->model);
            delete ctx;
            return nullptr;
        
        }
        ctx->sampler = llama_sampler_chain_init(defaultParams);
        if (!ctx->sampler) {
            llama_free(ctx->ctx);
            llama_model_free(ctx->model);
            delete ctx;
            return nullptr;
        }
        llama_sampler_chain_add(ctx->sampler, llama_sampler_init_temp(0.8f));
        llama_sampler_chain_add(ctx->sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

        // TODO: charger le modèle GGUF via llama_model_load_from_file + llama_init_from_model
        return static_cast<LlamaHandle>(ctx);
    }

    BRIDGE_API int32_t llama_bridge_generate(LlamaHandle handle, const char* prompt, TokenCallback cb, void* user_data) {
        auto* ctx = static_cast<BridgeContext*>(handle);
        if (!ctx || !prompt || !cb) {
            return -1;
        }

        // Stub de test pour valider le P/Invoke et le streaming token par token avant branchement llama.cpp
        const char* fake_tokens[] = { "[stub:", ctx->model.c_str(), "] ", prompt };
        for (const char* part : fake_tokens) {
            if (part) {
                cb(part, user_data);
            }
        }

        return 0;
    }

    BRIDGE_API void llama_bridge_free(LlamaHandle handle) {
        auto* ctx = static_cast<BridgeContext*>(handle);
        if (!ctx) {
            return;
        }

        // TODO: libérer llama_context et llama_model proprement
        delete ctx;
    }

} // extern "C"