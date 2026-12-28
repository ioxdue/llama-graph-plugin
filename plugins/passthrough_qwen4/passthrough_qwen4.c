#include "llama-graph-plugin.h"

#include <stdlib.h>
#include <string.h>

typedef struct {
    const struct llama_model * model;
    const struct llama_graph_host_api_v1 * host;
    uint32_t magic;
} passthrough_state_t;

static void * pt_init(const struct llama_model * model, const struct llama_graph_host_api_v1 * host_api, const char * args_str) {
    (void) args_str;
    if (!model || !host_api || host_api->api_version != LLAMA_GRAPH_PLUGIN_ABI_VERSION) {
        return NULL;
    }
    passthrough_state_t * st = (passthrough_state_t *) calloc(1, sizeof(passthrough_state_t));
    if (!st) {
        return NULL;
    }
    st->model = model;
    st->host  = host_api;
    st->magic = 0x50545134u; /* "PTQ4" */
    /* Bind dynamic imports from ggml.dll and ggml-base.dll explicitly (zero static ggml) */
    (void) ggml_backend_dev_count();
    (void) ggml_time_us();
    return st;
}

static int pt_override_memory_hparams(void * state, struct llama_graph_memory_cfg_v1 * mem_cfg) {
    (void) state;
    (void) mem_cfg;
    return 0; /* standard memory layout */
}

static uint64_t pt_topology_hash(void * state, const struct llama_graph_ubatch_meta_v1 * meta) {
    passthrough_state_t * st = (passthrough_state_t *) state;
    const struct llama_graph_hparams_v1 * hp = st->host->get_hparams(st->model);
    uint64_t h = 14695981039346656037ULL;
    const uint64_t vals[4] = {
        (uint64_t) st->magic,
        (uint64_t) (hp ? hp->n_layer : 0),
        (uint64_t) (meta ? meta->n_tokens : 0),
        (uint64_t) (meta ? meta->is_reserve_pass : 0),
    };
    for (int i = 0; i < 4; ++i) {
        h ^= vals[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static struct ggml_tensor * pt_build_body(void * state, void * bctx, int is_reserve_pass) {
    (void) is_reserve_pass;
    passthrough_state_t * st = (passthrough_state_t *) state;
    const struct llama_graph_host_api_v1 * h = st->host;
    const struct llama_graph_hparams_v1 * hp = h->get_hparams(st->model);
    if (!hp) {
        return NULL;
    }

    struct ggml_tensor * x = h->init_body(bctx);
    if (!x) {
        return NULL;
    }

    for (uint32_t il = 0; il < hp->n_layer; ++il) {
        if (il < LLAMA_GRAPH_PLUGIN_MAX_LAYERS && hp->is_ple[il]) {
            x = h->build_ple(bctx, x, (int32_t) il);
        }
        if (il < LLAMA_GRAPH_PLUGIN_MAX_LAYERS && hp->is_recr[il]) {
            x = h->build_recurrent_layer(bctx, x, (int32_t) il, 1);
        } else {
            x = h->build_attn(bctx, x, NULL, NULL, (int32_t) il, 1);
        }
        x = h->build_moe_ffn(bctx, x, (int32_t) il);
    }

    return x;
}

static void pt_destroy(void * state) {
    free(state);
}

static const struct llama_graph_plugin_v1 g_plugin = {
    /*.abi_version             =*/ LLAMA_GRAPH_PLUGIN_ABI_VERSION,
    /*.name                    =*/ "passthrough_qwen4",
    /*.init                    =*/ pt_init,
    /*.override_memory_hparams =*/ pt_override_memory_hparams,
    /*.topology_hash           =*/ pt_topology_hash,
    /*.build_body              =*/ pt_build_body,
    /*.destroy                 =*/ pt_destroy,
    /*.on_model_loaded         =*/ NULL,
};

#ifdef _WIN32
__declspec(dllexport)
#endif
const struct llama_graph_plugin_v1 * llama_graph_plugin_entry(void) {
    return &g_plugin;
}
