#include "llama-graph-plugin.h"
#include "gguf.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LOOP_EPS 1e-6f
#define MAX_MIXERS 64
#define MAX_PATH_LEN 1024

typedef struct {
    int32_t il;
    char norm_name [128];
    char a_name    [128];
    char b_name    [128];
    char gamma_name[128];
    char opd_name  [128];
    struct ggml_tensor * norm;
    struct ggml_tensor * mix_a;
    struct ggml_tensor * mix_b;
    struct ggml_tensor * gamma;
    struct ggml_tensor * opd;
} loop_mixer_t;

typedef struct {
    const struct llama_model * model;
    const struct llama_graph_host_api_v1 * host;

    char     file_path[MAX_PATH_LEN];
    char     bridge_device[32];
    int      passes;
    int      has_cd_override;
    float    cd_omega;
    uint32_t core_start;
    uint32_t core_end;
    uint32_t n_phys;
    uint32_t n_slots_allocated;

    /* Loaded adapter weights for the active bundle T */
    struct ggml_context * tensor_ctx;
    ggml_backend_buffer_t buf;
    struct ggml_tensor * norm_s;
    struct ggml_tensor * norm_a;
    struct ggml_tensor * entry_a;
    struct ggml_tensor * entry_b;
    struct ggml_tensor * gs;
    struct ggml_tensor * gm;
    loop_mixer_t mixers[MAX_MIXERS];
    int n_mixers;
} looped_state_t;

static void parse_args(looped_state_t * st, const char * args_str) {
    st->passes = 3;
    strncpy(st->bridge_device, "auto", sizeof(st->bridge_device) - 1);
    st->file_path[0] = '\0';
    st->has_cd_override = 0;
    st->cd_omega = 0.0f;

    if (!args_str || !args_str[0]) {
        return;
    }
    const char * p = args_str;
    while (*p) {
        const char * comma = strchr(p, ',');
        size_t len = comma ? (size_t) (comma - p) : strlen(p);
        if (len > 0 && len < MAX_PATH_LEN + 64) {
            char tok[MAX_PATH_LEN + 64];
            memcpy(tok, p, len);
            tok[len] = '\0';
            char * eq = strchr(tok, '=');
            if (eq) {
                *eq = '\0';
                const char * k = tok;
                const char * v = eq + 1;
                if (strcmp(k, "file") == 0) {
                    strncpy(st->file_path, v, sizeof(st->file_path) - 1);
                    st->file_path[sizeof(st->file_path) - 1] = '\0';
                } else if (strcmp(k, "passes") == 0) {
                    st->passes = atoi(v);
                } else if (strcmp(k, "bridge_device") == 0) {
                    strncpy(st->bridge_device, v, sizeof(st->bridge_device) - 1);
                    st->bridge_device[sizeof(st->bridge_device) - 1] = '\0';
                } else if (strcmp(k, "cd_omega") == 0) {
                    st->has_cd_override = 1;
                    st->cd_omega = (float) atof(v);
                }
            }
        }
        if (!comma) {
            break;
        }
        p = comma + 1;
    }
}

static int check_f32_tensor(const struct gguf_context * gctx, struct ggml_context * mctx, const char * name, int64_t ne0, int64_t ne1, int64_t ne2) {
    if (gguf_find_tensor(gctx, name) < 0) {
        fprintf(stderr, "looped_qwen4: missing required tensor '%s'\n", name);
        return 0;
    }
    struct ggml_tensor * t = ggml_get_tensor(mctx, name);
    if (!t || t->type != GGML_TYPE_F32) {
        fprintf(stderr, "looped_qwen4: tensor '%s' must be F32\n", name);
        return 0;
    }
    if (ne0 >= 0 && t->ne[0] != ne0) {
        fprintf(stderr, "looped_qwen4: tensor '%s' ne[0]=%lld != %lld\n", name, (long long) t->ne[0], (long long) ne0);
        return 0;
    }
    if (ne1 >= 0 && t->ne[1] != ne1) {
        fprintf(stderr, "looped_qwen4: tensor '%s' ne[1]=%lld != %lld\n", name, (long long) t->ne[1], (long long) ne1);
        return 0;
    }
    if (ne2 >= 0 && t->ne[2] != ne2) {
        fprintf(stderr, "looped_qwen4: tensor '%s' ne[2]=%lld != %lld\n", name, (long long) t->ne[2], (long long) ne2);
        return 0;
    }
    return 1;
}

static void * lq_init(const struct llama_model * model, const struct llama_graph_host_api_v1 * host_api, const char * args_str) {
    if (!model || !host_api || host_api->api_version != LLAMA_GRAPH_PLUGIN_ABI_VERSION) {
        return NULL;
    }
    const struct llama_graph_hparams_v1 * hp = host_api->get_hparams(model);
    if (!hp) {
        return NULL;
    }

    looped_state_t * st = (looped_state_t *) calloc(1, sizeof(looped_state_t));
    if (!st) {
        return NULL;
    }
    st->model  = model;
    st->host   = host_api;
    st->n_phys = hp->n_layer_phys;
    (void) ggml_backend_dev_count(); /* explicitly bind ggml.dll dynamically */
    parse_args(st, args_str);

    if (st->passes < 1 || st->passes > 3) {
        fprintf(stderr, "looped_qwen4: invalid passes=%d (expected 1, 2, or 3)\n", st->passes);
        free(st);
        return NULL;
    }
    if (st->passes == 1) {
        fprintf(stderr, "looped_qwen4: passes=1 (stock pass-through mode, adapter bypassed)\n");
        return st;
    }
    if (!st->file_path[0]) {
        fprintf(stderr, "looped_qwen4: missing required 'file=<path>' in --graph-plugin-args\n");
        free(st);
        return NULL;
    }

    /* Validate GGUF metadata & read loop.info.weight */
    struct ggml_context * mctx = NULL;
    struct gguf_init_params gp = { /*.no_alloc=*/ true, /*.ctx=*/ &mctx };
    struct gguf_context * gctx = gguf_init_from_file(st->file_path, gp);
    if (!gctx || !mctx) {
        fprintf(stderr, "looped_qwen4: failed to open GGUF '%s'\n", st->file_path);
        if (gctx) gguf_free(gctx);
        if (mctx) ggml_free(mctx);
        free(st);
        return NULL;
    }

    int64_t info_id = gguf_find_tensor(gctx, "loop.info.weight");
    if (info_id < 0) {
        fprintf(stderr, "looped_qwen4: missing 'loop.info.weight' in '%s'\n", st->file_path);
        gguf_free(gctx);
        ggml_free(mctx);
        free(st);
        return NULL;
    }
    struct ggml_tensor * info_t = ggml_get_tensor(mctx, "loop.info.weight");
    int64_t n_info = ggml_nelements(info_t);
    if (!info_t || info_t->type != GGML_TYPE_F32 || n_info < 4 || n_info > 10) {
        fprintf(stderr, "looped_qwen4: invalid 'loop.info.weight' tensor\n");
        gguf_free(gctx);
        ggml_free(mctx);
        free(st);
        return NULL;
    }

    float loop_info[10] = { 0 };
    FILE * fp = fopen(st->file_path, "rb");
    if (!fp) {
        fprintf(stderr, "looped_qwen4: fopen('%s') failed\n", st->file_path);
        gguf_free(gctx);
        ggml_free(mctx);
        free(st);
        return NULL;
    }
    size_t off = gguf_get_data_offset(gctx) + gguf_get_tensor_offset(gctx, info_id);
    if (fseek(fp, (long) off, SEEK_SET) != 0 || fread(loop_info, sizeof(float), (size_t) n_info, fp) != (size_t) n_info) {
        fprintf(stderr, "looped_qwen4: failed reading loop.info.weight bytes\n");
        fclose(fp);
        gguf_free(gctx);
        ggml_free(mctx);
        free(st);
        return NULL;
    }
    fclose(fp);

    st->core_start = (uint32_t) loop_info[0];
    st->core_end   = (uint32_t) loop_info[1];
    if (!st->has_cd_override && n_info == 10 && st->passes >= 2 && st->passes <= 8) {
        st->cd_omega = loop_info[3 + st->passes - 2];
    }
    if (st->core_start == 0 || st->core_start >= st->core_end || st->core_end > st->n_phys) {
        fprintf(stderr, "looped_qwen4: invalid core [%u, %u) for n_phys=%u\n", st->core_start, st->core_end, st->n_phys);
        gguf_free(gctx);
        ggml_free(mctx);
        free(st);
        return NULL;
    }

    const int64_t n_embd = (int64_t) hp->n_embd;
    const int64_t hc     = (int64_t) hp->hc_mult;
    const int64_t hc_dim = n_embd * hc;
    const int T = st->passes;
    char nm[128];

    int ok = 1;
    snprintf(nm, sizeof(nm), "loop%d.entry_norm_s.weight", T); ok &= check_f32_tensor(gctx, mctx, nm, n_embd, hc, 1);
    snprintf(nm, sizeof(nm), "loop%d.entry_norm_a.weight", T); ok &= check_f32_tensor(gctx, mctx, nm, n_embd, hc, 1);
    snprintf(nm, sizeof(nm), "loop%d.entry_a.weight",      T); ok &= check_f32_tensor(gctx, mctx, nm, 2 * hc_dim, -1, 1);
    snprintf(nm, sizeof(nm), "loop%d.entry_b.weight",      T); ok &= check_f32_tensor(gctx, mctx, nm, -1, hc_dim, 1);
    snprintf(nm, sizeof(nm), "loop%d.entry_gs.weight",     T); ok &= check_f32_tensor(gctx, mctx, nm, n_embd, hc, T - 1);
    snprintf(nm, sizeof(nm), "loop%d.entry_gm.weight",     T); ok &= check_f32_tensor(gctx, mctx, nm, n_embd, hc, T - 1);

    st->n_mixers = 0;
    for (uint32_t il = st->core_start; il < st->core_end; ++il) {
        snprintf(nm, sizeof(nm), "blk.%u.loop%d_mix_a.weight", il, T);
        if (gguf_find_tensor(gctx, nm) < 0) {
            continue;
        }
        if (st->n_mixers >= MAX_MIXERS) {
            ok = 0;
            break;
        }
        loop_mixer_t * mx = &st->mixers[st->n_mixers++];
        mx->il = (int32_t) il;
        snprintf(mx->norm_name,  sizeof(mx->norm_name),  "blk.%u.loop%d_mix_norm.weight",  il, T);
        snprintf(mx->a_name,     sizeof(mx->a_name),     "blk.%u.loop%d_mix_a.weight",     il, T);
        snprintf(mx->b_name,     sizeof(mx->b_name),     "blk.%u.loop%d_mix_b.weight",     il, T);
        snprintf(mx->gamma_name, sizeof(mx->gamma_name), "blk.%u.loop%d_mix_gamma.weight", il, T);
        snprintf(mx->opd_name,   sizeof(mx->opd_name),   "blk.%u.loop%d_mix_opd.weight",   il, T);
        ok &= check_f32_tensor(gctx, mctx, mx->norm_name,  n_embd, hc, 1);
        ok &= check_f32_tensor(gctx, mctx, mx->a_name,     hc_dim, -1, 1);
        ok &= check_f32_tensor(gctx, mctx, mx->b_name,     -1, hc_dim, 1);
        ok &= check_f32_tensor(gctx, mctx, mx->gamma_name, n_embd, hc, T - 1);
        ok &= check_f32_tensor(gctx, mctx, mx->opd_name,   n_embd, hc, T - 1);
    }

    gguf_free(gctx);
    ggml_free(mctx);
    if (!ok) {
        free(st);
        return NULL;
    }

    fprintf(stderr, "looped_qwen4: validated T=%d core=[%u, %u) mixers=%d cd_omega=%.3f bridge_device=%s\n",
            st->passes, st->core_start, st->core_end, st->n_mixers, st->cd_omega, st->bridge_device);
    return st;
}

static int lq_override_memory_hparams(void * state, struct llama_graph_memory_cfg_v1 * cfg) {
    looped_state_t * st = (looped_state_t *) state;
    if (!st || st->passes <= 1) {
        return 0;
    }
    const uint32_t width  = st->core_end - st->core_start;
    const uint32_t n_virt = (uint32_t) (st->passes - 1) * width;
    const uint32_t n_slot = st->n_phys + n_virt;
    if (n_slot > LLAMA_GRAPH_PLUGIN_MAX_LAYERS) {
        fprintf(stderr, "looped_qwen4: %u slots exceed max %u\n", n_slot, (unsigned) LLAMA_GRAPH_PLUGIN_MAX_LAYERS);
        return 0;
    }
    cfg->n_layer_all          = n_slot;
    cfg->n_layer_nextn        = 0; /* Disable MTP when passes > 1 */
    cfg->shares_layer_weights = 1; /* Disable sched_copy_experts */
    for (uint32_t i = 0; i < n_virt; ++i) {
        cfg->slot_to_phys[i] = (int32_t) (st->core_start + (i % width));
    }
    st->n_slots_allocated = n_slot;
    return 1;
}

static struct ggml_tensor * clone_tensor_meta(struct ggml_context * dst_ctx, const struct ggml_tensor * src, const char * name) {
    struct ggml_tensor * t = ggml_new_tensor(dst_ctx, src->type, ggml_n_dims(src), src->ne);
    ggml_set_name(t, name);
    return t;
}

static int upload_tensor_from_file(FILE * fp, const struct gguf_context * gctx, size_t data_off, const char * name, struct ggml_tensor * dst) {
    int64_t ti = gguf_find_tensor(gctx, name);
    if (ti < 0) {
        return 0;
    }
    size_t nbytes = ggml_nbytes(dst);
    void * tmp = malloc(nbytes);
    if (!tmp) {
        return 0;
    }
    size_t off = data_off + gguf_get_tensor_offset(gctx, ti);
    int ok = (fseek(fp, (long) off, SEEK_SET) == 0 && fread(tmp, 1, nbytes, fp) == nbytes);
    if (ok) {
        ggml_backend_tensor_set(dst, tmp, 0, nbytes);
    }
    free(tmp);
    return ok;
}

static int ensure_tensor_metas(looped_state_t * st) {
    if (st->norm_a != NULL) {
        return 1;
    }
    struct ggml_context * mctx = NULL;
    struct gguf_init_params gp = { true, &mctx };
    struct gguf_context * gctx = gguf_init_from_file(st->file_path, gp);
    if (!gctx || !mctx) {
        if (gctx) gguf_free(gctx);
        if (mctx) ggml_free(mctx);
        return 0;
    }
    int n_tensors = 6 + st->n_mixers * 5;
    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * (size_t) (n_tensors + 8),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    st->tensor_ctx = ggml_init(ip);
    if (!st->tensor_ctx) {
        gguf_free(gctx);
        ggml_free(mctx);
        return 0;
    }
    const int T = st->passes;
    char ns_name[128], na_name[128], ea_name[128], eb_name[128], gs_name[128], gm_name[128];
    snprintf(ns_name, sizeof(ns_name), "loop%d.entry_norm_s.weight", T);
    snprintf(na_name, sizeof(na_name), "loop%d.entry_norm_a.weight", T);
    snprintf(ea_name, sizeof(ea_name), "loop%d.entry_a.weight",      T);
    snprintf(eb_name, sizeof(eb_name), "loop%d.entry_b.weight",      T);
    snprintf(gs_name, sizeof(gs_name), "loop%d.entry_gs.weight",     T);
    snprintf(gm_name, sizeof(gm_name), "loop%d.entry_gm.weight",     T);

    st->norm_s  = clone_tensor_meta(st->tensor_ctx, ggml_get_tensor(mctx, ns_name), ns_name);
    st->norm_a  = clone_tensor_meta(st->tensor_ctx, ggml_get_tensor(mctx, na_name), na_name);
    st->entry_a = clone_tensor_meta(st->tensor_ctx, ggml_get_tensor(mctx, ea_name), ea_name);
    st->entry_b = clone_tensor_meta(st->tensor_ctx, ggml_get_tensor(mctx, eb_name), eb_name);
    st->gs      = clone_tensor_meta(st->tensor_ctx, ggml_get_tensor(mctx, gs_name), gs_name);
    st->gm      = clone_tensor_meta(st->tensor_ctx, ggml_get_tensor(mctx, gm_name), gm_name);

    for (int i = 0; i < st->n_mixers; ++i) {
        loop_mixer_t * mx = &st->mixers[i];
        mx->norm  = clone_tensor_meta(st->tensor_ctx, ggml_get_tensor(mctx, mx->norm_name),  mx->norm_name);
        mx->mix_a = clone_tensor_meta(st->tensor_ctx, ggml_get_tensor(mctx, mx->a_name),     mx->a_name);
        mx->mix_b = clone_tensor_meta(st->tensor_ctx, ggml_get_tensor(mctx, mx->b_name),     mx->b_name);
        mx->gamma = clone_tensor_meta(st->tensor_ctx, ggml_get_tensor(mctx, mx->gamma_name), mx->gamma_name);
        mx->opd   = clone_tensor_meta(st->tensor_ctx, ggml_get_tensor(mctx, mx->opd_name),   mx->opd_name);
    }
    gguf_free(gctx);
    ggml_free(mctx);
    return 1;
}

static int lq_on_model_loaded(void * state) {
    looped_state_t * st = (looped_state_t *) state;
    if (!st || st->passes <= 1) {
        return 0;
    }

    ggml_backend_buffer_type_t buft = NULL;
    if (strcmp(st->bridge_device, "cpu") == 0) {
        ggml_backend_dev_t dev = st->host->get_dev_by_name("CPU");
        buft = dev ? ggml_backend_dev_buffer_type(dev) : NULL;
    } else if (strcmp(st->bridge_device, "gpu") == 0) {
        ggml_backend_dev_t dev = st->host->get_dev_by_name("GPUOpenCL");
        buft = dev ? ggml_backend_dev_buffer_type(dev) : NULL;
    } else if (strcmp(st->bridge_device, "htp") == 0) {
        ggml_backend_dev_t dev = st->host->get_dev_by_name("HTP0");
        buft = dev ? ggml_backend_dev_buffer_type(dev) : NULL;
    } else {
        buft = st->host->get_layer_buft(st->model, (int32_t) st->core_start);
    }
    if (!buft) {
        ggml_backend_dev_t dev = st->host->get_dev_by_name("CPU");
        buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();
    }

    if (!ensure_tensor_metas(st)) {
        return -1;
    }

    struct ggml_context * mctx = NULL;
    struct gguf_init_params gp = { true, &mctx };
    struct gguf_context * gctx = gguf_init_from_file(st->file_path, gp);
    if (!gctx || !mctx) {
        if (gctx) gguf_free(gctx);
        if (mctx) ggml_free(mctx);
        return -1;
    }

    const int T = st->passes;
    char ns_name[128], na_name[128], ea_name[128], eb_name[128], gs_name[128], gm_name[128];
    snprintf(ns_name, sizeof(ns_name), "loop%d.entry_norm_s.weight", T);
    snprintf(na_name, sizeof(na_name), "loop%d.entry_norm_a.weight", T);
    snprintf(ea_name, sizeof(ea_name), "loop%d.entry_a.weight",      T);
    snprintf(eb_name, sizeof(eb_name), "loop%d.entry_b.weight",      T);
    snprintf(gs_name, sizeof(gs_name), "loop%d.entry_gs.weight",     T);
    snprintf(gm_name, sizeof(gm_name), "loop%d.entry_gm.weight",     T);

    st->buf = ggml_backend_alloc_ctx_tensors_from_buft(st->tensor_ctx, buft);
    if (!st->buf) {
        fprintf(stderr, "looped_qwen4: failed to allocate bridge buffer on buft '%s'\n", ggml_backend_buft_name(buft));
        gguf_free(gctx);
        ggml_free(mctx);
        return -1;
    }
    ggml_backend_buffer_set_usage(st->buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    FILE * fp = fopen(st->file_path, "rb");
    if (!fp) {
        gguf_free(gctx);
        ggml_free(mctx);
        return -1;
    }
    size_t data_off = gguf_get_data_offset(gctx);
    int ok = 1;
    ok &= upload_tensor_from_file(fp, gctx, data_off, ns_name, st->norm_s);
    ok &= upload_tensor_from_file(fp, gctx, data_off, na_name, st->norm_a);
    ok &= upload_tensor_from_file(fp, gctx, data_off, ea_name, st->entry_a);
    ok &= upload_tensor_from_file(fp, gctx, data_off, eb_name, st->entry_b);
    ok &= upload_tensor_from_file(fp, gctx, data_off, gs_name, st->gs);
    ok &= upload_tensor_from_file(fp, gctx, data_off, gm_name, st->gm);
    for (int i = 0; i < st->n_mixers; ++i) {
        loop_mixer_t * mx = &st->mixers[i];
        ok &= upload_tensor_from_file(fp, gctx, data_off, mx->norm_name,  mx->norm);
        ok &= upload_tensor_from_file(fp, gctx, data_off, mx->a_name,     mx->mix_a);
        ok &= upload_tensor_from_file(fp, gctx, data_off, mx->b_name,     mx->mix_b);
        ok &= upload_tensor_from_file(fp, gctx, data_off, mx->gamma_name, mx->gamma);
        ok &= upload_tensor_from_file(fp, gctx, data_off, mx->opd_name,   mx->opd);
    }
    fclose(fp);
    gguf_free(gctx);
    ggml_free(mctx);

    if (!ok) {
        fprintf(stderr, "looped_qwen4: failed uploading bridge tensors\n");
        return -1;
    }
    fprintf(stderr, "looped_qwen4: allocated %.2f MiB bridge buffer on '%s' (T=%d, requested=%s)\n",
            (double) ggml_backend_buffer_get_size(st->buf) / (1024.0 * 1024.0),
            ggml_backend_buffer_name(st->buf), T, st->bridge_device);
    return 0;
}

static uint64_t lq_topology_hash(void * state, const struct llama_graph_ubatch_meta_v1 * meta) {
    looped_state_t * st = (looped_state_t *) state;
    uint64_t h = 14695981039346656037ULL;
    const uint64_t vals[6] = {
        0x4C5134563232ULL, /* "LQ4V22" */
        (uint64_t) st->passes,
        (uint64_t) st->core_start,
        (uint64_t) st->core_end,
        (uint64_t) (meta ? meta->n_tokens : 0),
        (uint64_t) (meta ? meta->is_reserve_pass : 0),
    };
    for (int i = 0; i < 6; ++i) {
        h ^= vals[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static struct ggml_tensor * lq_rms(struct ggml_context * ctx, struct ggml_tensor * x) {
    return ggml_sqrt(ctx, ggml_scale_bias(ctx, ggml_mean(ctx, ggml_sqr(ctx, x)), 1.0f, LOOP_EPS));
}

static struct ggml_tensor * lq_rms_match(struct ggml_context * ctx, struct ggml_tensor * src, struct ggml_tensor * ref) {
    return ggml_mul(ctx, src, ggml_div(ctx, lq_rms(ctx, ref), lq_rms(ctx, src)));
}

static struct ggml_tensor * lq_norm(struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * w1) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, LOOP_EPS), w1);
}

static struct ggml_tensor * lq_pass(struct ggml_context * ctx, struct ggml_tensor * g, int p) {
    return ggml_view_2d(ctx, g, g->ne[0], g->ne[1], g->nb[1], (size_t) (p - 1) * g->nb[2]);
}

static struct ggml_tensor * lq_lowrank(struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * b,
        struct ggml_tensor * x, int64_t n_embd, int64_t hc, int64_t nt) {
    struct ggml_tensor * y = ggml_mul_mat(ctx, b, ggml_mul_mat(ctx, a, x));
    return ggml_reshape_3d(ctx, y, n_embd, hc, nt);
}

static struct ggml_tensor * run_block(const struct llama_graph_host_api_v1 * h, const struct llama_graph_hparams_v1 * hp,
        void * bctx, struct ggml_tensor * x, int32_t il) {
    if (il >= 0 && il < LLAMA_GRAPH_PLUGIN_MAX_LAYERS && hp->is_ple[il]) {
        x = h->build_ple(bctx, x, il);
    }
    if (il >= 0 && il < LLAMA_GRAPH_PLUGIN_MAX_LAYERS && hp->is_recr[il]) {
        x = h->build_recurrent_layer(bctx, x, il, 1);
    } else {
        x = h->build_attn(bctx, x, NULL, NULL, il, 1);
    }
    return h->build_moe_ffn(bctx, x, il);
}

static struct ggml_tensor * lq_build_body(void * state, void * bctx, int is_reserve_pass) {
    looped_state_t * st = (looped_state_t *) state;
    const struct llama_graph_host_api_v1 * h = st->host;
    const struct llama_graph_hparams_v1 * hp = h->get_hparams(st->model);
    if (!hp) {
        return NULL;
    }

    struct ggml_tensor * res_hc = h->init_body(bctx);
    if (!res_hc) {
        return NULL;
    }

    if (st->passes <= 1) {
        for (uint32_t il = 0; il < hp->n_layer_phys; ++il) {
            res_hc = run_block(h, hp, bctx, res_hc, (int32_t) il);
        }
        return res_hc;
    }

    if (!ensure_tensor_metas(st)) {
        fprintf(stderr, "looped_qwen4: failed to initialize tensor metadata\n");
        return NULL;
    }
    if (!st->buf) {
        /* Dry-run (e.g. common_params_fit with no_alloc=true): back meta tensors with a CPU weights buffer so ggml_gallocr sees valid buffer_ids */
        ggml_backend_dev_t dev = st->host->get_dev_by_name("CPU");
        ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();
        st->buf = ggml_backend_alloc_ctx_tensors_from_buft(st->tensor_ctx, buft);
        if (!st->buf) {
            fprintf(stderr, "looped_qwen4: failed to allocate dry-run bridge buffer\n");
            return NULL;
        }
        ggml_backend_buffer_set_usage(st->buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }

    struct ggml_context * ctx0 = h->get_ggml_ctx(bctx);
    const int64_t n_embd   = (int64_t) hp->n_embd;
    const int64_t hc       = (int64_t) hp->hc_mult;
    const int64_t n_tokens = (int64_t) h->get_n_tokens(bctx);
    const uint32_t start   = st->core_start;
    const uint32_t end     = st->core_end;
    const uint32_t width   = end - start;
    const uint32_t n_phys  = st->n_phys;

    /* With is_reserve_pass=true, always build worst-case pass count supported by allocated slots */
    int run_passes = st->passes;
    if (is_reserve_pass && st->n_slots_allocated >= n_phys + (uint32_t) (st->passes - 1) * width) {
        run_passes = st->passes;
    }

    /* Prelude: [0, start) */
    for (uint32_t il = 0; il < start; ++il) {
        res_hc = run_block(h, hp, bctx, res_hc, (int32_t) il);
    }
    struct ggml_tensor * anchor = res_hc;

    /* Pass 0 on physical cache slots [start, end) */
    for (uint32_t il = start; il < end; ++il) {
        res_hc = run_block(h, hp, bctx, res_hc, (int32_t) il);
    }
    struct ggml_tensor * s0     = res_hc;
    struct ggml_tensor * s_prev = res_hc;

    /* Workspace entry & recurrent core passes p = 1..T-1 on isolated virtual slots */
    struct ggml_tensor * na = lq_norm(ctx0, anchor, st->norm_a);
    for (int p = 1; p < run_passes; ++p) {
        struct ggml_tensor * ns    = lq_norm(ctx0, s_prev, st->norm_s);
        struct ggml_tensor * s_hat = lq_rms_match(ctx0, ns, anchor);
        struct ggml_tensor * cat   = ggml_concat(ctx0,
                ggml_reshape_2d(ctx0, ns, n_embd * hc, n_tokens),
                ggml_reshape_2d(ctx0, na, n_embd * hc, n_tokens), 0);
        struct ggml_tensor * delta = lq_lowrank(ctx0, st->entry_a, st->entry_b, cat, n_embd, hc, n_tokens);
        delta = lq_rms_match(ctx0, delta, anchor);

        struct ggml_tensor * x = ggml_add(ctx0, anchor,
                ggml_mul(ctx0, ggml_sub(ctx0, s_hat, anchor), lq_pass(ctx0, st->gs, p)));
        x = ggml_add(ctx0, x, ggml_mul(ctx0, delta, lq_pass(ctx0, st->gm, p)));
        h->cb(bctx, x, "loop_entry", p);

        const uint32_t base = n_phys + (uint32_t) (p - 1) * width;
        for (uint32_t ip = start; ip < end; ++ip) {
            for (int mi = 0; mi < st->n_mixers; ++mi) {
                const loop_mixer_t * mx = &st->mixers[mi];
                if ((uint32_t) mx->il != ip) {
                    continue;
                }
                struct ggml_tensor * u = ggml_reshape_2d(ctx0, lq_norm(ctx0, s_prev, mx->norm), n_embd * hc, n_tokens);
                struct ggml_tensor * d = lq_lowrank(ctx0, mx->mix_a, mx->mix_b, u, n_embd, hc, n_tokens);
                d = lq_rms_match(ctx0, d, x);
                x = ggml_add(ctx0,
                        ggml_mul(ctx0, x, lq_pass(ctx0, mx->opd, p)),
                        ggml_mul(ctx0, d, lq_pass(ctx0, mx->gamma, p)));
                h->cb(bctx, x, "loop_mix", (int32_t) ip);
            }
            x = run_block(h, hp, bctx, x, (int32_t) (base + (ip - start)));
        }
        s_prev = x;
    }
    res_hc = s_prev;

    /* LoopCD-Hidden (off when cd_omega == 0, default in v2.2) */
    if (st->cd_omega != 0.0f) {
        struct ggml_tensor * ext = ggml_add(ctx0, res_hc, ggml_scale(ctx0, ggml_sub(ctx0, res_hc, s0), st->cd_omega));
        res_hc = lq_rms_match(ctx0, ext, res_hc);
        h->cb(bctx, res_hc, "loop_cd", -1);
    }

    /* Coda: [end, n_phys) */
    for (uint32_t il = end; il < n_phys; ++il) {
        res_hc = run_block(h, hp, bctx, res_hc, (int32_t) il);
    }

    return res_hc;
}

static void lq_destroy(void * state) {
    looped_state_t * st = (looped_state_t *) state;
    if (!st) {
        return;
    }
    if (st->buf) {
        ggml_backend_buffer_free(st->buf);
        st->buf = NULL;
    }
    if (st->tensor_ctx) {
        ggml_free(st->tensor_ctx);
        st->tensor_ctx = NULL;
    }
    free(st);
}

static const struct llama_graph_plugin_v1 g_plugin = {
    /*.abi_version             =*/ LLAMA_GRAPH_PLUGIN_ABI_VERSION,
    /*.name                    =*/ "looped_qwen4",
    /*.init                    =*/ lq_init,
    /*.override_memory_hparams =*/ lq_override_memory_hparams,
    /*.topology_hash           =*/ lq_topology_hash,
    /*.build_body              =*/ lq_build_body,
    /*.destroy                 =*/ lq_destroy,
    /*.on_model_loaded         =*/ lq_on_model_loaded,
};

#ifdef _WIN32
__declspec(dllexport)
#endif
const struct llama_graph_plugin_v1 * llama_graph_plugin_entry(void) {
    return &g_plugin;
}
