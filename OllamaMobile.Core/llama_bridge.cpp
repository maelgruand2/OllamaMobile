#include "pch.h"
#include "llama_bridge.h"
#include "llama.h"


#include <cstring>
#include <string>
#include <mutex>
#include <vector>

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

    BRIDGE_API int32_t llama_bridge_generate(
        LlamaHandle handle,
        const char* prompt,
        TokenCallback cb,
        void* user_data
    ) {
        auto* ctx = static_cast<BridgeContext*>(handle);
        if (!ctx || !ctx->ctx || !ctx->model || !ctx->vocab || !ctx->sampler || !prompt || prompt[0] == '\0' || !cb) {
            return -1;
        }

        const int32_t prompt_len = static_cast<int32_t>(std::strlen(prompt));
        int32_t n_tokens = llama_tokenize(ctx->vocab, prompt, prompt_len, nullptr, 0, true, true);
        if (n_tokens < 0) {
            n_tokens = -n_tokens;
        }
        if (n_tokens == 0) {
            return -2;
        }

        std::vector<llama_token> tokens(static_cast<size_t>(n_tokens));
        const int32_t actual = llama_tokenize(
            ctx->vocab,
            prompt,
            prompt_len,
            tokens.data(),
            static_cast<int32_t>(tokens.size()),
            true,
            true
        );
        if (actual < 0) {
            return -2;
        }
        tokens.resize(static_cast<size_t>(actual));

        llama_batch_ext* batch = llama_batch_ext_init(ctx->ctx);
        if (!batch) {
            return -3;
        }

        llama_batch_ext_clear(batch);
        for (size_t i = 0; i < tokens.size(); ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
            llama_pos pos = static_cast<llama_pos>(i);
            llama_batch_ext_set_pos(batch, idx, &pos);
            if (i + 1 == tokens.size()) {
                llama_batch_ext_set_output_logits(batch, idx, true);
            }
        }

        if (llama_process(ctx->ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            llama_batch_ext_free(batch);
            return -3;
        }

        const int32_t max_tokens = ctx->n_ctx > 0 ? ctx->n_ctx : 512;
        std::vector<char> piece_buf(256, '\0');
        llama_pos cur_pos = static_cast<llama_pos>(tokens.size());

        for (int32_t i = 0; i < max_tokens; ++i) {
            const llama_token next_token = llama_sampler_sample(ctx->sampler, ctx->ctx, -1);

            if (llama_vocab_is_eog(ctx->vocab, next_token)) {
                break;
            }

            int32_t n_chars = llama_token_to_piece(
                ctx->vocab,
                next_token,
                piece_buf.data(),
                static_cast<int32_t>(piece_buf.size()) - 1,
                0,
                true
            );

            if (n_chars < 0) {
                piece_buf.resize(static_cast<size_t>(-n_chars) + 1, '\0');
                n_chars = llama_token_to_piece(
                    ctx->vocab,
                    next_token,
                    piece_buf.data(),
                    static_cast<int32_t>(piece_buf.size()) - 1,
                    0,
                    true
                );
            }

            if (n_chars > 0) {
                piece_buf[static_cast<size_t>(n_chars)] = '\0';
                cb(piece_buf.data(), user_data);
            }

            llama_batch_ext_clear(batch);
            const int32_t idx = llama_batch_ext_add_token(batch, 0, next_token);
            llama_batch_ext_set_pos(batch, idx, &cur_pos);
            llama_batch_ext_set_output_logits(batch, idx, true);
            cur_pos += 1;

            if (llama_process(ctx->ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                llama_batch_ext_free(batch);
                return -4;
            }
        }

        llama_batch_ext_free(batch);
        return 0;
    }

    BRIDGE_API void llama_bridge_free(LlamaHandle handle) {
        auto* ctx = static_cast<BridgeContext*>(handle);
        if (!ctx) {
            return;
        }

        if (ctx->sampler) {
            llama_sampler_free(ctx->sampler);
            ctx->sampler = nullptr;
        }
        if (ctx->ctx) {
            llama_free(ctx->ctx);
            ctx->ctx = nullptr;
        }
        if (ctx->model) {
            llama_model_free(ctx->model);
            ctx->model = nullptr;
        }

        delete ctx;
    }

} // extern "C"