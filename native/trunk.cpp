#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include "llama.h"
#include "placement.hpp"
#include "llama-model.h"
#include "llama-mmap.h"
#include "ggml-alloc.h"
#include <chrono>
#include <future>
#include <optional>
#include <immintrin.h>
#include "ggml-cpu.h"
#include "ggml-cpp.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "warm.hpp"
extern bool timing_active;
void reset_costs();
int verify_width = 2, verify_limit = 2;
bool wide_verification;
bool pi_capacity_ok(int);
bool replay_decode, verify_pair;
int draft_width;
ggml_tensor * pi_mtp_state;
static ggml_context * state_meta;
static ggml_backend_buffer_t state_buffer;
void reset_draft_replay();
bool placement_changed;
bool pi_bulk;

#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-idx.h"

namespace aerosnap {
// Private to the scratch build. KV, indexer, cell position and rs_pend
// still travel through normal sequence I/O. Only recurrent rows live here.
constexpr llama_state_seq_flags local_rows = 1u << 30;
static ggml_context * meta;
static ggml_backend_buffer_t storage;
static std::vector<ggml_tensor *> live, image;
static unsigned saves, loads;

static void reserve(llama_context * c, ggml_backend_dev_t dev) {
    auto * hybrid = dynamic_cast<llama_memory_hybrid *>(llama_get_memory(c));
    if (!hybrid) return;
    auto * r = hybrid->get_mem_recr();
    if (!r->rs_replay || r->size != 1 || r->rs_idx.size() != 1) return;
    auto buft = ggml_backend_dev_buffer_type(dev);
    size_t bytes = 0;
    for (auto * group : {&r->r_l, &r->p_l, &r->s_l, &r->spk_l, &r->spv_l, &r->spgb_l}) {
        for (auto * t : *group) {
            if (!t) continue;
            if (!t->buffer || ggml_backend_buffer_get_type(t->buffer) != buft ||
                !ggml_is_contiguous(t) || ggml_nbytes(t) != t->nb[1]) return;
            live.push_back(t);
            bytes += ggml_nbytes(t);
        }
    }
    if (live.empty()) return;
    meta = ggml_init({live.size()*ggml_tensor_overhead(), nullptr, true});
    if (!meta) return;
    for (auto * t : live) image.push_back(ggml_dup_tensor(meta, t));
    storage = ggml_backend_alloc_ctx_tensors_from_buft(meta, buft);
    std::fprintf(stderr, "[aerosnap] tensors=%zu bytes=%zu reserved=%zu\n",
                 live.size(), bytes, storage ? ggml_backend_buffer_get_size(storage) : 0);
}

static void close() {
    std::fprintf(stderr, "[aerosnap] saves=%u restores=%u\n", saves, loads);
    ggml_backend_buffer_free(storage);
    ggml_free(meta);
    storage = nullptr;
    meta = nullptr;
    live.clear();
    image.clear();
}
}

bool pi_checkpoint_tail;
void fjord_begin();
void fjord_end(bool);
static unsigned long long fjord_us[3], fjord_n[3];
constexpr int prefill_page = 512;
void restore_slots();
void draft_capture(bool);
uint8_t *draft_backup();
void lead_start(int);
void lead_finish(bool);
void pi_free_slots();
void release_replay();
void pi_release_wide(llama_context *);
void reserve_nextn(llama_context *);
ggml_backend_sched_t compute_sched(llama_context *);
void replace_compute(ggml_backend_sched_t);
bool reserve_compute(llama_context *, uint32_t);

// Keep the original gammas for graph variants without gated HC pre.
static ggml_context *gamma_meta;
static ggml_backend_buffer_t gamma_buffer;
static std::vector<std::pair<ggml_tensor *, ggml_tensor *>> gammas;

ggml_tensor *quarter_gamma(ggml_tensor *w) {
    for (auto &p : gammas) if (p.first == w) return p.second;
    return nullptr;
}


namespace proposal_weights {
static ggml_context * metadata;
static ggml_backend_buffer_t storage;
static ggml_tensor ** where[3];
static ggml_tensor * original[3];

bool prepare(llama_model * model, ggml_backend_dev_t gpu) {
    if (model->layers.size() != 41) return false;
    auto & layer = model->layers[40];
    where[0] = &layer.ffn_gate_exps;
    where[1] = &layer.ffn_up_exps;
    where[2] = &layer.ffn_down_exps;
    metadata = ggml_init({3*ggml_tensor_overhead(), nullptr, true});
    if (!metadata) return false;
    constexpr ggml_type type = GGML_TYPE_Q4_0;
    for (int i=0; i<3; ++i) {
        auto w = original[i] = *where[i];
        if (!w || w->type != GGML_TYPE_Q8_0 || !ggml_is_contiguous(w) ||
            !ggml_backend_buffer_is_host(w->buffer) || w->ne[2] != 256 ||
            w->ne[3] != 1 || w->ne[0]*w->ne[1] != (1<<20)) return false;
        *where[i] = ggml_new_tensor_3d(metadata, type, w->ne[0], w->ne[1], w->ne[2]);
        ggml_set_name(*where[i], w->name);
    }
    draft_capture(true);
    storage = ggml_backend_alloc_ctx_tensors_from_buft(metadata, ggml_backend_dev_buffer_type(gpu));
    draft_capture(false);
    if (!storage) return false;
    // The three contiguous Q4_0 projections share a single GGML buffer.
    bool contiguous=true;
    for (int i=0; i<3; ++i) {
        auto w=*where[i];
        if (w->buffer!=storage || ggml_nbytes(w)!=(144ull<<20) ||
            uintptr_t(w->data)-uintptr_t(ggml_backend_buffer_get_base(storage))!=i*(144ull<<20))
            contiguous=false;
    }
    auto backup=contiguous ? draft_backup() : nullptr;
    ggml_backend_buffer_set_usage(storage, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto decode = ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float;
    constexpr size_t batch = 4;
    // Four independent CPU batches. Keep every backend call on the loader.
    constexpr int lanes = 4;
    constexpr size_t elements = 1u << 20;
    const size_t stride = (*where[0])->nb[2];
    std::vector<float> scratch(lanes * elements);
    std::vector<uint8_t> packed(lanes * batch * stride);
    for (int i=0; i<3; ++i) {
        auto w = original[i];
        auto dst = *where[i];
        if (dst->nb[2] != stride) return false;
        // Declared last so an early return joins all readers before buffer release.
        std::future<bool> pending[lanes];
        const int batches = int(w->ne[2] / batch);
        for (int n=0; n<batches+lanes; ++n) {
            int slot = n % lanes;
            auto output = packed.data() + slot * batch * stride;
            if (n >= lanes) {
                if (!pending[slot].get()) return false;
                const size_t at=i*ggml_nbytes(dst)+(n-lanes)*batch*stride;
                constexpr size_t limit=420ull<<20;
                if (backup && at<limit)
                    std::memcpy(backup+at,output,std::min(batch*stride,limit-at));
                ggml_backend_tensor_set(dst, output, (n-lanes)*batch*stride, batch*stride);
            }
            if (n >= batches) continue;
            auto tmp = scratch.data() + slot * elements;
            auto src = static_cast<const char *>(w->data) + n*batch*w->nb[2];
            pending[slot] = std::async(std::launch::async, [=] {
                for (size_t k=0; k<batch; ++k) {
                    decode(src + k*w->nb[2], tmp, elements);
                    auto bytes = ggml_quantize_chunk(type, tmp, output + k*stride, 0,
                                                     w->ne[1], w->ne[0], nullptr);
                    if (bytes != stride) return false;
                }
                return true;
            });
        }
    }
    std::fprintf(stderr, "[mtp] proposal experts %.1f MiB\n", 3.*ggml_nbytes(*where[0])/1048576.);
    return true;
}
void close() {
    for (int i=0; i<3; ++i) *where[i] = original[i];
    ggml_backend_buffer_free(storage);
    ggml_free(metadata);
}
}

static bool prepare_gamma(llama_model *m, ggml_backend_dev_t device) {
    gamma_meta = ggml_init({2 * m->layers.size() * ggml_tensor_overhead(), nullptr, true});
    if (!gamma_meta) return false;
    for (size_t i = 13; i < m->layers.size(); ++i) {
        auto &l = m->layers[i];
        for (auto w : {l.hc_attn_norm, l.hc_ffn_norm}) {
            if (!w || w->type != GGML_TYPE_F32 || w->ne[0] != 2048 ||
                w->ne[1] != 4 || ggml_nelements(w) != 8192 || !ggml_is_contiguous(w) ||
                !w->buffer || ggml_backend_buffer_is_host(w->buffer)) continue;
            auto scaled = ggml_dup_tensor(gamma_meta, w);
            ggml_set_name(scaled, w->name);
            gammas.emplace_back(w, scaled);
        }
    }
    if (gammas.empty()) return false;
    gamma_buffer = ggml_backend_alloc_ctx_tensors_from_buft(gamma_meta, ggml_backend_dev_buffer_type(device));
    if (!gamma_buffer) return false;
    ggml_backend_buffer_set_usage(gamma_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    float values[8192];
    for (auto &p : gammas) {
        ggml_backend_tensor_get(p.first, values, 0, sizeof values);
        for (float &x : values) x *= 0.25f;
        ggml_backend_tensor_set(p.second, values, 0, sizeof values);
    }
    std::fprintf(stderr, "[hc] %zu quarter gammas prepared\n", gammas.size());
    return true;
}



struct MirrorInput {
    struct Shard { uintptr_t base; size_t size; HANDLE file; };
    std::vector<Shard> shards;
    struct Part {
        OVERLAPPED io{};
        size_t skip=0, take=0, offset=0;
        bool live=false;
    };
    static constexpr size_t bytes=4u<<20, depth=3;
    MirrorInput *peer[2]{}, *owner=nullptr;
    Part request[depth];
    char * window=nullptr;
    size_t payload=0, transferred=0;
    static inline thread_local MirrorInput * current=nullptr;

    MirrorInput() {
        current=this;
        window=static_cast<char *>(VirtualAlloc(nullptr,depth*bytes,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE));
        for (auto &r:request) r.io.hEvent=CreateEventW(nullptr,TRUE,FALSE,nullptr);
    }
    ~MirrorInput() {
        current=nullptr;
        for(auto &r:request) if(r.io.hEvent) CloseHandle(r.io.hEvent);
        for(auto s:shards) CloseHandle(s.file);
        if(window) VirtualFree(window,0,MEM_RELEASE);
    }

    bool upload(void *output, const void *src, size_t length) {
        if(!window || !output) return false;
        for(auto &r:request) if(!r.io.hEvent) return false;
        for (auto s:owner ? owner->shards : shards) {
            const size_t base=reinterpret_cast<uintptr_t>(src)-s.base;
            if(base>=s.size || length>s.size-base) continue;
            size_t pos=0, next=0;
            bool ok=true;
            // Always drain the outstanding reads, including on failure.
            auto consume=[&](size_t slot) {
                auto &r=request[slot];
                if(!r.live) return;
                DWORD got=0;
                if(!GetOverlappedResult(s.file,&r.io,&got,TRUE) || got < r.skip+r.take) ok=false;
                if(ok) {
                    std::memcpy(static_cast<char *>(output)+r.offset,window+slot*bytes+r.skip,r.take);
                    transferred+=got;
                }
                r.live=false;
            };
            while(pos<length && ok) {
                size_t slot=next++%depth;
                consume(slot);
                if(!ok) break;
                auto &r=request[slot];
                r.offset=pos;
                r.skip=(base+pos)&4095;
                r.take=std::min(length-pos,bytes-r.skip);
                DWORD size=DWORD((r.skip+r.take+4095)&~size_t(4095));
                auto event=r.io.hEvent;
                r.io={};
                r.io.hEvent=event;
                const size_t start=base+pos-r.skip;
                r.io.Offset=DWORD(start);
                r.io.OffsetHigh=DWORD(start>>32);
                if(!ReadFile(s.file,window+slot*bytes,size,nullptr,&r.io) && GetLastError()!=ERROR_IO_PENDING) ok=false;
                else r.live=true;
                pos+=r.take;
            }
            for(size_t i=0;i<depth;++i) consume(i);
            if(ok) payload+=length;
            return ok;
        }
        return false;
    }
};

void mirror_shard(void * file, const void * base, size_t size) {
    auto reader = MirrorInput::current;
    if (!reader) return;
    HANDLE direct = ReOpenFile(file, GENERIC_READ, FILE_SHARE_READ, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
    if (direct == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "[mirror-io] ReOpenFile error %lu\n", GetLastError());
        return;
    }
    reader->shards.push_back({reinterpret_cast<uintptr_t>(base), size, direct});
}

void cache_allocate(int il);
void *cache_data(int il);
bool cache_init(ggml_backend_dev_t dev);
void cache_reset();
static bool keep_experts = false;
void cache_step(bool one,bool pair=false);
void cache_close();

namespace {
llama_context *ctx;
struct ExpertMirror {
    llama_layer *layer;
    ggml_context *metadata;
    ggml_backend_buffer_t buffer;
    ggml_tensor *host[3], *gpu[3], *original[3];
    ggml_backend_buffer_t alias{};


    bool allocate(llama_layer &l, ggml_backend_dev_t device, int il) {
        layer = &l;
        host[0] = l.ffn_gate_exps;
        host[1] = l.ffn_up_exps;
        host[2] = l.ffn_down_exps;
        metadata = ggml_init({6 * ggml_tensor_overhead(), nullptr, true});
        if (!metadata) return false;
        for (int i = 0; i < 3; ++i) {
            auto w = host[i];
            if (!w || w->type != GGML_TYPE_Q6_K || !ggml_is_contiguous(w) ||
                !ggml_backend_buffer_is_host(w->buffer)) return false;
            gpu[i] = ggml_dup_tensor(metadata, w);
            ggml_set_name(gpu[i], w->name);
        }
        cache_allocate(il);
        buffer = ggml_backend_alloc_ctx_tensors_from_buft(metadata, ggml_backend_dev_buffer_type(device));
        cache_allocate(-1);
        if (!buffer) return false;
        ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (int i = 0; i < 3; ++i) {
            size_t bytes = ggml_nbytes(host[i]);
            if (bytes != (210ull<<20) || static_cast<char *>(gpu[i]->data) -
                static_cast<char *>(ggml_backend_buffer_get_base(gpu[i]->buffer)) != i*bytes) return false;
        }
        return cache_data(il) != nullptr;
    }

    static constexpr size_t bytes = 210ull<<20;

    void fill(MirrorInput *input, char *dst, bool *loaded) const {
        auto io=[&](int i) {
            auto *lane=i==2 ? input : input->peer[i];
            return lane->upload(dst+i*bytes,host[i]->data,bytes);
        };
        auto a=std::async(std::launch::async,io,0);
        auto b=std::async(std::launch::async,io,1);
        loaded[2]=io(2);
        loaded[0]=a.get();
        loaded[1]=b.get();
    }

    bool finish(int il, const bool *loaded) {
        for (int i = 0; i < 3; ++i) {
            if (!loaded[i]) {
                constexpr size_t step=8u<<20;
                for (size_t off=0;off<bytes;off+=step)
                    ggml_backend_tensor_set(gpu[i], static_cast<char *>(host[i]->data)+off,
                                            off,std::min(step,bytes-off));
            }
        }
        // A single coherent allocation backs CPU prefill and GPU decode.
        auto ptr=static_cast<char *>(cache_data(il));
        if (!ptr) return false;
        alias=ggml_backend_cpu_buffer_from_ptr(ptr,630ull<<20);
        if (!alias) return false;
        ggml_backend_buffer_set_usage(alias,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for(int i=0;i<3;++i) {
            auto old=original[i]=host[i];
            auto view=ggml_dup_tensor(metadata,old);
            ggml_set_name(view,old->name);
            if(ggml_backend_tensor_alloc(alias,view,ptr+i*(210ull<<20)) != GGML_STATUS_SUCCESS) return false;
            if(std::memcmp(view->data,old->data,64)) return false;
            host[i]=view;

        }
        return true;
    }

    void select(bool decode) {
        auto weights = decode ? gpu : host;
        layer->ffn_gate_exps = weights[0];
        layer->ffn_up_exps = weights[1];
        layer->ffn_down_exps = weights[2];
    }
} mirrors[31];

static bool decoding = false;
static void select_path(bool decode) {
    if (decoding == decode) return;
    placement_changed = true;
    decoding = decode;
    for (int i=0;i<14;++i) mirrors[i].select(decode);
}
llama_batch_ext *batch;
float hidden[9*2048];
llama_context *draft_ctx;
llama_batch_ext *draft_batch;
std::vector<float> states;

bool captured;
bool hidden_queued;
ggml_backend_buffer_t pi_read_buffer;
float * pi_read_row;
ggml_threadpool_t pool;
decltype(&ggml_threadpool_free) release_pool;

bool evaluate(ggml_tensor *t, bool ask, void *) {
    // Qwen4EXP exposes the wider, pre-mixer MTP state as n_embd_out in 88405c1af.
    // The actual input to output.weight is the 2048-wide final mixer result.
    if (std::strcmp(t->name, "result_norm") == 0) {
        if (ask) return true;
        if (t->type == GGML_TYPE_F32 && t->ne[0] == 2048 && t->ne[1] > 0) {
            if (verify_pair && t->ne[1]!=verify_width) return false;
            if (!hidden_queued)
                ggml_backend_tensor_get(t, hidden, verify_pair ? 0 : (t->ne[1]-1)*t->nb[1], (verify_pair ? verify_width : 1)*2048*sizeof(float));
            if (hidden_queued && draft_width)
                std::copy_n(pi_read_row, 2048, hidden);
            hidden_queued = false;
            captured = true;
        }
        return true;
    }
    return false;
}
}

int fjord_down(const ggml_tensor *w) {
    for (int l=0;l<14;++l) if (mirrors[l].gpu[2]==w) return l;
    return -1;
}
void pi_read_complete() { hidden_queued = true; }
void queue_hidden(ggml_backend_t gpu, ggml_tensor * t) {
    size_t offset = draft_width ? (t->ne[1]-1)*t->nb[1] : 0;
    ggml_backend_tensor_get_async(gpu, t, draft_width ? pi_read_row : hidden, offset, (draft_width ? 1 : t->ne[1])*2048*sizeof(float));
    hidden_queued = true;
}

int context_window = 4096;
static bool prefill_chunk;
extern "C" __declspec(dllexport) int configure_context(int n) {
    if (ctx || (n != 4096 && n != 131072 && n != 262144 && n != 270336)) return 0;
    context_window = n;
    return 1;
}

extern "C" __declspec(dllexport) int init(const char *model, const char *libdir) {
    if (ctx || !model || !libdir) return 1;
    ggml_backend_load_all_from_path(libdir);
    llama_backend_init();
    static ggml_backend_dev_t devices[] = {ggml_backend_dev_by_name("Vulkan0"), nullptr};
    auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!devices[0] || !cpu) return 2;
    auto buft = ggml_backend_dev_buffer_type(cpu);
    static const llama_model_tensor_buft_override overrides[] = {
        {R"(^output\.weight$)", buft},
        {"per_layer_token_embd", buft},
        {q6_layout::experts, buft},
        {R"(^blk\.40\.ffn_(up|gate|down)_exps\.weight$)", buft},
        {nullptr, nullptr},
    };
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.load_mtp = true;
    mp.tensor_buft_overrides = overrides;
    mp.n_gpu_layers = -2;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    llama_model * m;
    {
        MirrorInput left,right,input;
        input.peer[0]=&left;
        input.peer[1]=&right;
        left.owner=right.owner=&input;
        m = llama_model_load_from_file(model, mp); // pass shard 00001-of-00002
        if (!m) return 3;
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        auto allocate = [&](int i) {
            return mirrors[i].allocate(m->layers.at(q6_layout::layers[i]), devices[0], i);
        };
        if (!allocate(0)) return 8;
        auto alloc = Clock::now() - start;
        Clock::duration upload{}, overlap{};
        int fallback = 0;
        for (int i=0;i<31;++i) {
            // Only the caller touches GGML, Vulkan and the thread-local bank selector.
            // One upload owns all stream windows until get(), even on allocation failure.
            auto *dst = static_cast<char *>(cache_data(i));
            bool loaded[3];
            Clock::time_point begin, end;
            auto pending = std::async(std::launch::async, [&] {
                begin = Clock::now();
                mirrors[i].fill(&input, dst, loaded);
                end = Clock::now();
            });
            auto before = Clock::now();
            bool ok = i == 30 || allocate(i+1);
            auto after = Clock::now();
            pending.get();
            if (!ok || !mirrors[i].finish(i, loaded)) return 8;
            mirrors[i].select(i>=14);
            fallback += std::count(loaded, loaded+3, false);
            upload += end - begin;
            if (i < 30) {
                alloc += after - before;
                overlap += std::max(Clock::duration::zero(),
                                    std::min(end, after) - std::max(begin, before));
            }
        }
        auto ms = [](Clock::duration dt) { return std::chrono::duration<double,std::milli>(dt).count(); };
        std::fprintf(stderr, "[cirrusload] wall_ms=%.1f alloc_ms=%.1f upload_ms=%.1f overlap_ms=%.1f fallback=%d\n",
                     ms(Clock::now()-start), ms(alloc), ms(upload), ms(overlap), fallback);
        std::fprintf(stderr, "[mirror-io] payload %zu read %zu bytes\n",
                     input.payload+left.payload+right.payload,
                     input.transferred+left.transferred+right.transferred);
    }
    std::fprintf(stderr,"[alias] all expert mirrors shared with CPU prefill\n");
    if (!proposal_weights::prepare(m, devices[0])) return 8;
    if (!prepare_gamma(m, devices[0])) return 9;
    ahead::model=m;
    auto ple = m->get_tensor("per_layer_token_embd.weight");
    if (ple && ggml_backend_buffer_is_host(ple->buffer)) {
        m->can_prefetch.insert(ple);
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = context_window;
    cp.n_ubatch = 3*prefill_page;
    cp.swa_full = false;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = 9;
    wide_verification = std::getenv("ZEN_VERIFY8") && !std::strcmp(std::getenv("ZEN_VERIFY8"), "1")
                        && context_window == 4096;
    cp.n_rs_seq = wide_verification ? 7 : 3;
    if (context_window > 4096) cp.n_batch = cp.n_ubatch = prefill_page;
    cp.no_perf = false;
    cp.n_threads = cp.n_threads_batch = 12;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = evaluate;
    if (llama_model_n_embd(m) == 2048) ctx = llama_init_from_model(m, cp);
    if (!ctx) {
        llama_model_free(m);
        return 4;
    }
    if(llama_n_rs_seq(ctx) < cp.n_rs_seq || llama_model_n_embd_out(m)!=8192) return 11;
    llama_set_embeddings_nextn(ctx,true,false);
    auto host = ggml_backend_dev_host_buffer_type(devices[0]);
    pi_read_buffer = ggml_backend_buft_alloc_buffer(host, 2048*sizeof(float));
    if (!pi_read_buffer) return 12;
    pi_read_row = static_cast<float *>(ggml_backend_buffer_get_base(pi_read_buffer));
    cp.ctx_type=LLAMA_CONTEXT_TYPE_MTP;
    state_meta = ggml_init({ggml_tensor_overhead(), nullptr, true});
    pi_mtp_state = ggml_new_tensor_2d(state_meta, GGML_TYPE_F32, 8192, 1);
    state_buffer = ggml_backend_alloc_ctx_tensors_from_buft(state_meta, ggml_backend_dev_buffer_type(devices[0]));
    if (!state_buffer) return 12;
    cp.n_rs_seq=0; cp.n_outputs_max=cp.n_outputs_max_per_seq=1;
    cp.n_batch=cp.n_ubatch=256;
    auto idx = m->hparams.indexer_head_size;
    m->hparams.indexer_head_size = 0;
    draft_ctx=llama_init_from_model(m,cp);
    m->hparams.indexer_head_size = idx;
    if(!draft_ctx) return 12;
    llama_set_embeddings_nextn(draft_ctx,true,true);
    // nextn extraction changes both graph shapes. Account for the new
    // scheduler allocations before the first device budget sample.

    reserve_nextn(ctx);
    reserve_nextn(draft_ctx);
    draft_batch=llama_batch_ext_init(draft_ctx);
    size_t avail,total;
    ggml_backend_dev_memory(devices[0],&avail,&total);
    std::fprintf(stderr,"[mtp] reserved before slots, free %.2f MiB\n",avail/1048576.);
    // Both arms pay the same reservation before expert budgeting.
    const char * cache_mode = std::getenv("Q6_PI_CACHE");
    if (!cache_mode || std::strcmp(cache_mode, "0"))
        aerosnap::reserve(ctx, devices[0]);
    if (!cache_init(devices[0])) return 10;
    size_t free_bytes=0,total_bytes=0;
    ggml_backend_dev_memory(devices[0], &free_bytes, &total_bytes);
    std::fprintf(stderr,"[cache] free after head, trunk, MTP and slots %.1f of %.1f MiB\n",
                 free_bytes/1048576.,total_bytes/1048576.);
    auto reg = ggml_backend_dev_backend_reg(cpu);
    auto create_pool = reinterpret_cast<decltype(&ggml_threadpool_new)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new"));
    release_pool = reinterpret_cast<decltype(&ggml_threadpool_free)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free"));
    if (!create_pool || !release_pool) return 6;
    auto params = ggml_threadpool_params_default(cp.n_threads);
    pool = create_pool(&params);
    if (!pool) return 7;
    llama_attach_threadpool(ctx, pool, pool);
    batch = llama_batch_ext_init(ctx);
    return 0;
}

static bool compact_compute;
ggml_tensor * device_mirror(ggml_tensor * weight) {
    if (weight->type!=GGML_TYPE_Q6_K) return nullptr;
    for (int i=0;i<14;++i) for(int side=0;side<3;++side)
        if (mirrors[i].host[side]==weight) return mirrors[i].gpu[side];
    return nullptr;
}
static size_t sample_compute(const char *phase) {
    auto sched = compute_sched(ctx);
    for (int i=0; i<ggml_backend_sched_get_n_backends(sched); ++i) {
        auto backend = ggml_backend_sched_get_backend(sched,i);
        auto dev = ggml_backend_get_device(backend);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        size_t avail=0, total=0;
        ggml_backend_dev_memory(dev,&avail,&total);
        auto bytes = ggml_backend_sched_get_buffer_size(sched,backend);
        std::fprintf(stderr,"[layout] %s compute %.2f MiB free %.2f MiB used %.2f MiB\n",
                     phase,bytes/1048576.,avail/1048576.,(total-avail)/1048576.);
        return bytes;
    }
    return 0;
}

static bool switch_compute(bool compact) {
    using clock = std::chrono::steady_clock;
    auto start = clock::now();
    llama_synchronize(ctx);
    auto old = sample_compute(compact ? "prefill" : "decode");
    replace_compute(compute_sched(ctx));
    auto released = clock::now();
    uint32_t tokens = compact ? verify_limit : std::min(llama_n_ctx(ctx),llama_n_ubatch(ctx));
    if (!reserve_compute(ctx,tokens)) return false;
    compact_compute = compact;
    auto now = sample_compute(compact ? "pair-reserve" : "batch-reserve");
    std::fprintf(stderr,"[layout] tokens=%u saved %.2f MiB sync+release %.3f ms total %.3f ms\n",
                 tokens,(double(old)-now)/1048576.,
                 std::chrono::duration<double,std::milli>(released-start).count(),
                 std::chrono::duration<double,std::milli>(clock::now()-start).count());
    return true;
}

static DWORD faults() {
    PROCESS_MEMORY_COUNTERS stats{};
    K32GetProcessMemoryInfo(GetCurrentProcess(),&stats,sizeof stats);
    return stats.PageFaultCount;
}
static DWORD initial_faults;
extern "C" __declspec(dllexport) void report_host() {
    sample_compute("decode-end");
    std::fprintf(stderr,"[ple] %u demand calls, %.1f us/data-dependent row batch\n",
                 warm::count,warm::micros/std::max(1u,warm::count));
    ahead::report();
    MEMORYSTATUSEX info{sizeof(info)};
    GlobalMemoryStatusEx(&info);
    std::fprintf(stderr, "[alias] free RAM %.1f MiB, decode page faults %lu\n",
        info.ullAvailPhys / 1048576., faults()-initial_faults);
}
void report_reads();

extern "C" __declspec(dllexport) void close_pool() {
    ahead::close();
    warm::close();
    pi_release_wide(ctx);
    release_replay();
    aerosnap::close();
    pi_free_slots();
    ggml_backend_buffer_free(pi_read_buffer);
    ggml_backend_buffer_free(state_buffer);
    ggml_free(state_meta);
    ggml_backend_buffer_free(gamma_buffer);
    ggml_free(gamma_meta);
    proposal_weights::close();
    for(int a=0;a<3;++a) if(fjord_n[a])
        std::fprintf(stderr,"[fjord] arm=%d tails=%llu tail_us=%llu\n",a,fjord_n[a],fjord_us[a]);
    cache_close();
    for (auto &mirror : mirrors) {
        for (int k=0;k<3;++k) mirror.host[k]=mirror.original[k];
        mirror.select(false);
        ggml_backend_buffer_free(mirror.alias);
        ggml_backend_buffer_free(mirror.buffer);
        ggml_free(mirror.metadata);
    }
    report_reads();
    llama_detach_threadpool(ctx);
    release_pool(pool);
    pool = nullptr;
}

// One sequence per process. Returned buffers are valid until the next forward.
namespace prefix { const float * append(const int32_t *, int); }
extern "C" __declspec(dllexport) const float *forward(const int32_t *ids, int n, bool reset, bool split) {
    const bool extra = !split && !reset && n == 8;
    if (extra && (!wide_verification || !pi_capacity_ok(8))) return nullptr;
    verify_pair=!split && ((!reset && (n==2 || n==verify_limit || extra)) || (reset && n==4 && verify_limit==4));
    verify_width = verify_pair ? n : verify_limit;
    timing_active = !reset;
    if (reset) {
        ahead::drain();
        ahead::history.clear();
        ahead::stats={};
        warm::micros=0; warm::count=0;
        reset_draft_replay();
        reset_costs();
        if (!keep_experts) cache_reset();
    }
    captured = false;
    if (!ctx || !ids || n <= 0) return nullptr;
    auto mem = llama_get_memory(ctx);
    if (reset) llama_memory_clear(mem, true);
    llama_pos pos = llama_memory_seq_pos_max(mem, 0) + 1;
    if (n > int(llama_n_ctx(ctx)) - pos) return nullptr;
    ahead::decode=!reset && n==1;
    if(!ahead::decode && !verify_pair) ahead::pending=false;
    ahead::history.insert(ahead::history.end(),ids,ids+n);
    select_path(n == 1 || verify_pair);
    states.resize(size_t(n+1)*8192);
    if (reset) std::fill_n(states.data(),8192,0.f);
    size_t offset=8192;
    // The tail bypasses the loan bank. Join its restore even on failure.
    // A failure between consecutive bulks must not leak overwritten
    // proposal weights to a later call. Normal completion keeps the original
    // async restore and its future joins before the next draft.
    struct PendingPages {
        bool dirty=false;
        ~PendingPages() {
            if (dirty) {
                ::llama_synchronize(ctx);
                restore_slots();
                pi_bulk=false;
            }
        }
    } pages;
    std::future<void> restoring;
    if (n > 1 && !verify_pair && compact_compute && !switch_compute(false)) return nullptr;
    while (n) {
        int count = std::min(n, prefill_page);
        // Match the completion server checkpoint boundaries for hybrid models.
        if (split) for (int tail : {4 + prefill_page, 4}) {
            if (n > tail) count = std::min(count, n - tail);
        }
        if (true && split && n > prefill_page+4) {
            const int span = n-4;
            const int left = 1+(span-1)%prefill_page;
            if ((span<=2*prefill_page || (span<=3*prefill_page && !pos)) && left > 8 && pos+span < 2048) {
                count = span;
            } else if (n-count >= 2*prefill_page+4 && pos+2*prefill_page < 2048) {
                count = 2*prefill_page;
            }
        }
        llama_batch_ext_clear(batch);
        for (int i = 0; i < count; ++i, ++pos) {
            if (llama_batch_ext_add_token(batch, 0, *ids++) < 0 ||
                !llama_batch_ext_set_pos(batch, i, &pos)) return nullptr;
        }
        if(verify_pair) for(int j=0;j<count-1;++j) if(!llama_batch_ext_set_output_logits(batch,j,true)) return nullptr;
        if (count == n) llama_batch_ext_set_output_logits(batch, count - 1, true);
        hidden_queued = false;
        replay_decode = (verify_pair || (count == 1 && n == 1));
        pi_bulk = count > 8;
        if (pi_bulk) pages.dirty=true;
        cache_step(verify_width<=8 && decoding && (count==1 || verify_pair),verify_pair);
        if (pi_bulk) lead_start(count);
        pi_checkpoint_tail = split && !decoding && offset > 8192 &&
                             n == count && count == 4 && verify_width == 4 && verify_limit == 4;
        const int fjord_arm=pi_checkpoint_tail ? (int(bool(true))) : -1;
        const bool resident=pi_checkpoint_tail && (true);
        std::chrono::steady_clock::time_point fjord_start;
        if (fjord_arm>=0) fjord_start=std::chrono::steady_clock::now();
        if (resident) {
            select_path(true);
            fjord_begin();
        }
        const int tail_rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (resident) {
            select_path(false);
            if (tail_rc) fjord_end(false);
        }
        pi_checkpoint_tail = false;
        if (tail_rc) {
            if (pi_bulk) lead_finish(false);
            return nullptr;
        }
        if(!ahead::decode) ahead::pending=false;
        llama_synchronize(ctx);
        if (resident) fjord_end(true);
        if (fjord_arm>=0) {
            fjord_us[fjord_arm]+=std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now()-fjord_start).count();
            ++fjord_n[fjord_arm];
        }
        if (pi_bulk) lead_finish(true);
        if (pi_bulk && n-count<=8) {
            if (split && !decoding && n-count==4) {
                restoring=std::async(std::launch::async,[]() {
                    restore_slots();
                    _mm_sfence();
                });
            } else restore_slots();
            pages.dirty=false;
        }
        pi_bulk = false;
        auto h=llama_get_embeddings_nextn(ctx);
        if(!h) return nullptr;
        std::copy_n(h,size_t(count)*8192,states.data()+offset);
        offset+=size_t(count)*8192;
        n -= count;
    }
    if (!prefill_chunk && !compact_compute && captured) {
        select_path(true);
        // Reuse the resident prefill workspace across verification rounds.
    }
    if(reset) initial_faults=faults();
    return captured ? hidden + ((reset && verify_pair) ? (verify_width-1)*2048 : 0) : nullptr;
}
extern "C" __declspec(dllexport) int reject_last() {
    auto mem=llama_get_memory(ctx);
    auto last=llama_memory_seq_pos_max(mem,0);
    ahead::history.pop_back();
    return last>0 && llama_memory_seq_rm(mem,0,last,-1)
        && llama_memory_seq_pos_max(mem,0)==last-1;
}

// Row t consumes token t and the preceding trunk residual (zero at BOS).
// Scoped to one page. set_inputs consumes the view synchronously.
static thread_local float * prime_rows;
static thread_local size_t prime_count;
bool pi_prime_active() { return prime_rows != nullptr; }

struct PrimePage {
    PrimePage(float * rows, size_t count) {
        prime_rows = rows;
        prime_count = count;
    }
    ~PrimePage() { prime_rows = nullptr; prime_count = 0; }
};

float * pi_prime_input(const std::vector<int32_t> & idx, std::vector<float> & packed) {
    GGML_ASSERT(prime_rows && !idx.empty());
    constexpr size_t width = 8192;
    bool linear = true;
    for (size_t i = 0; i < idx.size(); ++i) {
        GGML_ASSERT(size_t(idx[i]) < prime_count);
        linear &= size_t(idx[i]) == size_t(idx[0]) + i;
    }
    if (linear) return prime_rows + size_t(idx[0])*width;
    // Preserve the allocator's order even if a future splitter permutes rows.
    packed.resize(idx.size()*width);
    for (size_t i = 0; i < idx.size(); ++i)
        std::memcpy(packed.data()+i*width, prime_rows+size_t(idx[i])*width, width*sizeof(float));
    return packed.data();
}

static bool filling_draft;
bool pi_prompt_tail = false;
extern "C" __declspec(dllexport) const float *draft(const int32_t *ids,int n,bool reset) {
    if (!ids || n <= 0) return nullptr;
    verify_pair=false;
    ahead::decode=false;
    if (!filling_draft) ahead::issue(ids[n-1]);
    replay_decode=false;
    cache_step(false);
    timing_active=false;
    auto mem=llama_get_memory(draft_ctx);
    if(reset) llama_memory_clear(mem,true);
    int pos=llama_memory_seq_pos_max(mem,0)+1;
    // Keep only the draft inputs backed by verified trunk states.
    int base_pos=llama_memory_seq_pos_max(llama_get_memory(ctx),0)+2-n-int(filling_draft);
    if (base_pos < 0 || n > context_window - base_pos) return nullptr;
    if (pos>base_pos && !llama_memory_seq_rm(mem,0,base_pos,-1)) return nullptr;
    pos=llama_memory_seq_pos_max(mem,0)+1;
    if(pos!=base_pos) return nullptr;
    size_t base=reset ? 0 : 8192;
    if(base+size_t(n)*8192>states.size()) return nullptr;
    // A rejected proposal leaves the verified first token in history.
    // Rebuild its draft KV alongside the correction, using its original input.
    int32_t pair[2];
    if(!reset && n==1 && !filling_draft) {
        if(pos<=0 || size_t(pos)!=ahead::history.size()) return nullptr;
        if(!llama_memory_seq_rm(mem,0,pos-1,-1) ||
           llama_memory_seq_pos_max(mem,0)!=pos-2) return nullptr;
        --pos;
        pair[0]=ahead::history.back();
        pair[1]=ids[0];
        ids=pair;
        base=0;
        n=2;
    }
    captured=false;
    while(n) {
        int k=std::min(n,filling_draft ? 256 : 255);
        // A single token without state means recursive MTP. Keep that distinction.
        float * page = filling_draft && k > 1 && (true) ? states.data()+base : nullptr;
        llama_batch_ext_clear(draft_batch);
        for(int i=0;i<k;++i,++pos,base+=8192) {
            llama_pos p=pos;
            if(llama_batch_ext_add_token(draft_batch,0,*ids++)!=i ||
               !llama_batch_ext_set_pos(draft_batch,i,&p) ||
               (!page && !llama_batch_ext_set_embd_state(draft_batch,i,{states.data()+base,1,8192}))) return nullptr;
        }
        if(!llama_batch_ext_set_output_logits(draft_batch,k-1,true)) return nullptr;
        captured=false;
        hidden_queued=false;
        draft_width = !reset && k>=2 && k<=9 ? k : 0;
        if (filling_draft) draft_width = 0;
        replay_decode = draft_width != 0;
        pi_prompt_tail = filling_draft && k < 256;
        std::optional<PrimePage> view;
        if (page) view.emplace(page, k);
        int rc=llama_process(draft_ctx,LLAMA_PROCESS_TYPE_DECODE,draft_batch);
        pi_prompt_tail = false;
        replay_decode=false;
        draft_width=0;
        if(rc) return nullptr;
        llama_synchronize(draft_ctx);
        n-=k;
    }
    // Row zero survives the next forward resize. Save the newest input even
    // after a repair, so successive rejections advance by exactly one row.
    if((!filling_draft && !captured) || llama_memory_seq_pos_max(mem,0)!=pos-1) return nullptr;
    if(base>8192) std::copy_n(states.data()+base-8192,8192,states.data());
    return hidden;
}

extern "C" __declspec(dllexport) unsigned long long free_vram() {
    size_t available=0,total=0;
    ggml_backend_dev_memory(ggml_backend_dev_by_name("Vulkan0"),&available,&total);
    return available;
}


// Reserve for the whole request. A final pair or a short round must not
// shrink the graph used to append the next prompt.
#define PI_VERIFY_LIMIT verify_limit
extern "C" __declspec(dllexport) int pi_max_verify() {
    return wide_verification && pi_capacity_ok(8) ? 8 : 4;
}
extern "C" __declspec(dllexport) int set_width(int n) {
    if ((n != 2 && n != 4) || int(llama_n_rs_seq(ctx)) < n-1) return 0;
    verify_limit = n;
    return 1;
}

// Keep the verified trunk and its CPU token history at the same boundary.
extern "C" __declspec(dllexport) int trim_main(int n) {
    auto mem = llama_get_memory(ctx);
    if (n < 1 || n >= verify_width || states.size() < size_t(n+2)*8192) return 0;
    int end = int(ahead::history.size())-n;
    if (end < 1 || !llama_memory_seq_rm(mem, 0, end, -1) ||
        llama_memory_seq_pos_max(mem, 0) != end-1) return 0;
    ahead::history.resize(end);
    states.resize(states.size() - size_t(n)*8192);
    return 1;
}

// Vulkan's routed matvec ends at eight rows. Only a fully accepted chain
// needs the ninth (bonus) prediction. Preserve the residuals for the draft.
extern "C" __declspec(dllexport) const float * bonus(int32_t token) {
    std::vector<float> kept;
    kept.swap(states);
    auto h = forward(&token, 1, false, false);
    if (!h) return nullptr;
    kept.insert(kept.end(), states.begin()+8192, states.end());
    states.swap(kept);
    return h;
}

// Each recursive draft takes the previous MTP token and all four residual streams.
// The next anchored draft will discard these tentative KV rows.
extern "C" __declspec(dllexport) const float * next_draft(int32_t token) {
    auto mem = llama_get_memory(draft_ctx);
    llama_pos pos = llama_memory_seq_pos_max(mem, 0)+1;
    if (pos >= context_window) return nullptr;
    llama_batch_ext_clear(draft_batch);
    if (llama_batch_ext_add_token(draft_batch, 0, token) != 0 ||
        !llama_batch_ext_set_pos(draft_batch, 0, &pos) ||
        !llama_batch_ext_set_output_logits(draft_batch, 0, true)) return nullptr;
    captured = hidden_queued = false;
    draft_width = 1;
    replay_decode = true;
    int rc = llama_process(draft_ctx, LLAMA_PROCESS_TYPE_DECODE, draft_batch);
    replay_decode = false;
    draft_width = 0;
    if (rc) return nullptr;
    llama_synchronize(draft_ctx);
    return captured && llama_memory_seq_pos_max(mem, 0) == pos ? hidden : nullptr;
}

// Borrow the model already loaded by the trunk.
extern "C" {
__declspec(dllexport) const char * pi_template() {
    return llama_model_chat_template(ahead::model, nullptr);
}
__declspec(dllexport) int pi_encode(const char * text, int n, int32_t * ids, int cap) {
    return llama_tokenize(llama_model_get_vocab(ahead::model), text, n, ids, cap, false, true);
}
__declspec(dllexport) int pi_piece(int token, char * dst, int cap) {
    const auto * vocab = llama_model_get_vocab(ahead::model);
    if (llama_vocab_is_eog(vocab, token)) return 0;
    return llama_token_to_piece(vocab, token, dst, cap, 0, true);
}
}

// B/3316 has one sequence. Keep its live tail and one prompt boundary in RAM.
namespace prefix {
constexpr int row = 8192;
const char * mode = std::getenv("Q6_PI_CACHE");
const bool enabled = !mode || std::strcmp(mode, "0") != 0;
#ifdef PI_VERIFY_LIMIT
int & width = PI_VERIFY_LIMIT;
#else
int width = 2;
#endif
int prompt, reused, draft_start, anchor, rounds;
bool complete, saved, tool_reply;

int length(llama_context * c) {
    return llama_memory_seq_pos_max(llama_get_memory(c), 0) + 1;
}

// On gfx1100 even a masked V lane in a partial attention tile can change
// the reduction. A fork must not depend on the rejected continuation.
// Single sequence, contiguous FP16 values. At 4K this clears at most 40 MiB.
static bool clear_value_suffix(llama_context * c, int first) {
    auto * mem = dynamic_cast<llama_memory_hybrid *>(llama_get_memory(c));
    auto * kv = mem ? mem->get_mem_attn() : nullptr;
    if (!kv || first < 0 || uint32_t(first) > kv->get_size()) return false;
    const uint32_t size = kv->get_size();
    if (uint32_t(first) == size) return true;
    const auto layers = kv->get_layer_ids();
    ggml_context_ptr meta(ggml_init({(layers.size()+1)*ggml_tensor_overhead(), nullptr, true}));
    if (!meta) return false;
    for (auto il : layers) {
        auto * v = kv->get_v(meta.get(), il, size, {});
        if (!v->view_src || v->type != GGML_TYPE_F16 || v->ne[2] != size ||
            v->nb[2] != 2*v->ne[0]*v->ne[1] ||
            v->view_offs + size*v->nb[2] > ggml_nbytes(v->view_src)) return false;
        ggml_backend_tensor_memset(v->view_src, 0, v->view_offs + first*v->nb[2], (size-first)*v->nb[2]);
    }
    return !layers.empty();
}

struct Snapshot;
extern Snapshot main_state;
struct Snapshot {
    llama_state_seq_flags flags = 0;
    std::unique_ptr<uint8_t[]> data;
    size_t used = 0, capacity = 0;

    bool save(llama_context * c) {
        flags = this == &main_state && aerosnap::storage && (true)
              ? aerosnap::local_rows : 0;
        used = llama_state_seq_get_size_ext(c, 0, flags);
        if (used > capacity) {
            // Output-only bytes. No copying or clearing of the previous checkpoint.
            capacity = (used + 33554431) & ~size_t(33554431);
            data.reset(new uint8_t[capacity]);
        }
        if (!used || llama_state_seq_get_data_ext(c, data.get(), used, 0, flags) != used) return false;
        if (flags) {
            using namespace aerosnap;
            ggml_backend_tensor_copy_n(live.data(), image.data(), live.size());
            ++saves;
        }
        return true;
    }
    bool restore(llama_context * c, int n) {
        if (!used || llama_state_seq_set_data_ext(c, data.get(), used, 0, flags) != used ||
            length(c) != n) return false;
        if (flags) {
            using namespace aerosnap;
            ggml_backend_tensor_copy_n(image.data(), live.data(), live.size());
            ++loads;
        }
        return true;
    }
} main_state, draft_state;

float tail[2*row], output[2048];

// A short tool result can stay on the resident decode graph. Keep all
// residuals for the next draft, returning only the last output row.
const float * append(const int32_t * ids, int n) {
    std::vector<float> rows;
    rows.reserve(size_t(n+1)*row);
    rows.insert(rows.end(), states.begin(), states.begin()+row);
    const float * last = nullptr;
    // Warm the verification graph on real input. Retain the first one to
    // three rows and roll the rest back, so the last block is full width.
    if (width == 4 && n > width && n % width) {
        const int keep = n % width;
        ahead::issue(*ids);
        if (!forward(ids, width, false, false) || !trim_main(width-keep)) return nullptr;
        rows.insert(rows.end(), states.begin()+row, states.begin()+(keep+1)*row);
        ids += keep;
        n -= keep;
    }
    while (n) {
        int k = n >= width ? width : 1;
        if (k > 1) ahead::issue(*ids);
        auto h = forward(ids, k, false, false);
        if (!h) return nullptr;
        last = h+(k-1)*2048;
        rows.insert(rows.end(), states.begin()+row, states.end());
        ids += k;
        n -= k;
    }
    states.swap(rows);
    return last;
}


struct PiCheckpoint {
    Snapshot state;
    std::vector<float> rows;
    std::vector<int32_t> ids;
    bool split = false;

    bool load(const int32_t * p, int n, bool mode) {
        const int used = int(ids.size());
        if (!used || n - used < width || mode != split ||
            !std::equal(ids.begin(), ids.end(), p) || !state.restore(ctx, used)) return false;
        reset_draft_replay();
        ahead::history = ids;
        reused = used;
        return true;
    }
    void save(const int32_t * p, int n, bool mode, const std::vector<float>& full) {
        ids.clear();
        if (state.save(ctx)) {
            std::fprintf(stderr, "[prefix] %d %.1f MiB\n", n, state.used/1048576.);
            ids.assign(p, p+n);
            rows = full;
            split = mode;
        }
    }
} small, large;

const float * branch(const int32_t * ids, int n, bool mode) {
    if (!ctx || !ids || width != 4 || n <= prefill_page)
        return forward(ids, n, true, mode);
    if (n > int(llama_n_ctx(ctx))) return nullptr;

    std::vector<float> full;
    int cursor = 0;
    if (large.load(ids, n, mode)) {
        cursor = reused;
        full = large.rows;
    } else if (small.load(ids, n, mode)) {
        cursor = reused;
        full = small.rows;
    } else {
        cursor = 4;
        if (!forward(ids, cursor, true, mode)) return nullptr;
        full.swap(states);
    }
    auto take = [&](int stop) -> const float * {
        states.assign(full.end()-row, full.end());
        const float * h = append(ids+cursor, stop-cursor);
        if (h) {
            full.insert(full.end(), states.begin()+row, states.end());
            cursor = stop;
        }
        return h;
    };
    const int page = prefill_page;
    const int low = page*3/8;
    const int high = page+page/2;
    if (cursor < low) {
        if (!take(low)) return nullptr;
        small.save(ids, cursor, mode, full);
    }
    if (cursor < high && n > high+width) {
        if (!take(high)) return nullptr;
        large.save(ids, cursor, mode, full);
    }
    const int keep = (n-cursor)%width;
    if (keep) {
        ahead::issue(ids[cursor]);
        if (!forward(ids+cursor, width, false, false) || !trim_main(width-keep)) return nullptr;
        full.insert(full.end(), states.begin()+row, states.begin()+(keep+1)*row);
        cursor += keep;
    }
    const float * h = take(n);
    states.swap(full);
    return h;
}

int resume(const int32_t * ids, int n, std::vector<float> & carry) {
    if (!complete) return 0;
    auto & history = ahead::history;
    int p = int(history.size());
    int common = int(std::mismatch(ids, ids + std::min(n, p), history.begin()).first - ids);
    int lag = p - anchor;
    // Only the first draft input came from the trunk. Discard tentative
    // draft KV and replay the accepted tokens with their verified residuals.
    if (p > prompt && common == p && p < n && length(ctx) == p &&
        lag >= 0 && size_t(2+lag)*row <= states.size() &&
        (length(draft_ctx) == anchor ||
         (llama_memory_seq_rm(llama_get_memory(draft_ctx), 0, anchor, -1) && length(draft_ctx) == anchor))) {
        carry.assign(states.begin()+row, states.begin()+(2+lag)*row);
        return p;
    }
    // Repeated prompts and re-rendered tool XML can use the prompt boundary.
    // An edited plain-text reply starts a new branch. Re-evaluate it whole.
    if (!saved || common < prompt || (n != prompt && !tool_reply) ||
        !main_state.restore(ctx, prompt) ||
        !draft_state.restore(draft_ctx, prompt)) return 0;
    history.resize(prompt);
    states.assign(tail, tail+row);
    carry.assign(tail+row, tail+2*row);
    return prompt;
}
}

extern "C" __declspec(dllexport) const float * pi_forward(const int32_t * ids, int n, bool reset, bool split) {
    using namespace prefix;
    if (!ctx || !ids || n <= 0 || n > context_window) return nullptr;
    if (!reset) {
        if (!split && n >= 2) ++rounds;
        return forward(ids, n, false, split);
    }
    rounds = 0;

    ahead::drain();
    std::vector<float> carry;
    reused = enabled ? resume(ids, n, carry) : 0;
    complete = saved = false;
    if (reused && context_window == 4096 && std::getenv("ZEN_PIER_DENSE") &&
        !clear_value_suffix(ctx, reused)) return nullptr;
    draft_start = reused ? length(draft_ctx) : 0;
    prompt = n;
    // Run the draft up to each prompt block before reusing its residual buffer.
    // Its first row needs the previous block's last verified residual.
    int cursor = reused;
    if (context_window > 4096) {
        const int block = int(llama_n_ubatch(ctx));
        while (n - cursor > block) {
            prefill_chunk = true;
            auto current = forward(ids + cursor, block, !cursor, false);
            prefill_chunk = false;
            if (!current) return nullptr;
            if (cursor) states.insert(states.begin()+row, carry.begin(), carry.end());
            cursor += block;
            carry.assign(states.end()-row, states.end());
            filling_draft = true;
            auto ready = draft(ids + draft_start, cursor - draft_start, !draft_start);
            filling_draft = false;
            if (!ready || length(ctx) != cursor || length(draft_ctx) != cursor) return nullptr;
            draft_start = cursor;
        }
    }
    int fresh = n-cursor;
    // Keep the final four rows on the same path as a split cold prompt.
    static const char * tail_mode = std::getenv("ZEN_PREFILL_TAIL");
    const bool align_tail = split && context_window <= 4096 && tail_mode && !std::strcmp(tail_mode, "1");
    const int append_limit = width == 4 ? (align_tail ? 4 : 47) : 256;
    const float * result = !fresh ? output :
        !cursor ? forward(ids, n, true, split) :
        cursor == reused && fresh <= append_limit ? append(ids+cursor, fresh) :
        forward(ids+cursor, fresh, false, true);
    if (!result) return nullptr;
    // draft(false) starts at row 1. Row 0 is needed for its one-token repair.
    if (!carry.empty()) states.insert(states.begin()+row, carry.begin(), carry.end());
    std::copy_n(states.end()-2*row, 2*row, tail);
    if (result != output) std::copy_n(result, 2048, output);
    if (length(ctx) != n) return nullptr;
    saved = enabled && n <= 8192 && main_state.save(ctx);
    if (draft_start < n) {
        filling_draft = true;
        auto ready = draft(ids + draft_start, n - draft_start, !draft_start);
        filling_draft = false;
        if (!ready || length(draft_ctx) != n) return nullptr;
    }
    draft_start = anchor = n;
    states.assign(tail, tail + 2*row);
    saved = saved && draft_state.save(draft_ctx);
    return output;
}

// Optional eager capture after a real prefill. Replay only prompt tokens,
// restore the same checkpoint used for a repeated request, never touch MTP.
extern "C" __declspec(dllexport) int pi_warm_verify() {
    using namespace prefix;
    const bool pair = std::getenv("ZEN_PIN_PAIR") != nullptr;
    if (!saved || rounds || prompt < 1 || prompt+(pair ? 28 : 24) > context_window ||
        pi_max_verify()!=8 || length(ctx)!=prompt || length(draft_ctx)!=prompt) return 0;
    auto * idx = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx));
    const bool clean = idx && idx->get_mem_idx() && idx->get_kpool() && idx->get_kpool_by_order() &&
                       idx->mem_idx_stale_get() == llama_memory_hybrid_idx::stale_pos_clean();
    int32_t probe[8];
    for (int i=0; i<8; ++i) probe[i]=ahead::history[i%prompt];
    bool ok = true;
    for (int k : {2, 4, 8, 2, 4, 8}) {
        if (k == 2 && !pair) continue;
        if (!forward(probe, k, false, false)) { ok = false; break; }
    }
    ahead::drain();
    if (!main_state.restore(ctx, prompt)) return -1;
    if (ok && clean) {
        // This single-sequence snapshot includes the pooled keys in each indexer row.
        // Rebuild the cell map while restore's stale-from-zero marker is still set.
        idx->kpool_layout_update();
        idx->mem_idx_stale_clear();
    }
    ahead::history.resize(prompt);
    states.assign(tail, tail + 2*row);
    return ok ? 1 : -1;
}

extern "C" __declspec(dllexport) const float * pi_draft(const int32_t * ids, int n, bool reset) {
    using namespace prefix;
    if (!ids || n <= 0 || (reset && n <= draft_start)) return nullptr;
    // Rebuild deferred KV in one batch using verified tokens, including
    // corrections. The last sampled token is not yet in the trunk history.
    std::vector<int32_t> deferred;
    if (!reset && int(ahead::history.size()) + 1 - anchor > n) {
        deferred.assign(ahead::history.begin() + anchor, ahead::history.end());
        deferred.push_back(ids[n-1]);
        ids = deferred.data();
        n = int(deferred.size());
    }
    int skip = reset ? draft_start : 0;
    const float * result = draft(ids+skip, n-skip, reset && !skip);
    anchor = length(draft_ctx);
    return result;
}

extern "C" __declspec(dllexport) int pi_finish(int tools) {
    keep_experts = true;
    prefix::complete = prefix::enabled && prefix::rounds > 0;
    prefix::tool_reply = tools != 0;
    return prefix::reused;
}
extern "C" __declspec(dllexport) void pi_clear() {
    using namespace prefix;
    // Force ordinary cold prefill and draft initialization on the next request.
    // Those resets also clear the expert cache and draft replay.
    ahead::drain();
    ahead::history.clear();
    states.clear();
    keep_experts = false;
    complete = saved = tool_reply = false;
    prompt = reused = draft_start = anchor = rounds = 0;
    small = {}; large = {};
    main_state.flags=0;
    main_state.used=0;
    draft_state.used=0;
    width = 2;
}
extern "C" __declspec(dllexport) int pi_rounds() { return prefix::rounds; }
extern "C" __declspec(dllexport) int pi_stop(int token) {
    return llama_vocab_is_eog(llama_model_get_vocab(ahead::model), token);
}
extern "C" __declspec(dllexport) int pi_hits() {
    return int(ahead::history.size()) - prefix::prompt - prefix::rounds;
}

// A direct round leaves the draft at its last verified anchor. Keep the
// matching trunk residuals for the next pi_draft or prefix::resume.
extern "C" __declspec(dllexport) const float * pi_direct(const int32_t * ids, int n) {
    using namespace prefix;
    auto mem = llama_get_memory(draft_ctx);
    if (!ids || n <= 0 || anchor < 0 || size_t(anchor) > ahead::history.size()) return nullptr;
    if (length(draft_ctx) > anchor && !llama_memory_seq_rm(mem, 0, anchor, -1)) return nullptr;
    if (length(draft_ctx) != anchor) return nullptr;
    // Row zero is the one-token repair input. Row one supplies token anchor.
    size_t keep = (ahead::history.size() + 2 - anchor) * row;
    if (keep > states.size()) return nullptr;
    ahead::issue(*ids);
    std::vector<float> carry;
    carry.swap(states);
    carry.resize(keep);
    auto result = pi_forward(ids, n, false, false);
    if (!result) return nullptr;
    carry.insert(carry.end(), states.begin() + row, states.end());
    states.swap(carry);
    return result;
}

#include <immintrin.h>
extern "C" __declspec(dllexport) __attribute__((target("avx2")))
void pi_pack(const unsigned char *raw, int rows, unsigned char *scales,
             unsigned char *packed, unsigned char *exact) {
    for (int k=0; k<rows*64; ++k, raw+=34) {
        std::memcpy(scales+2*k,raw,2);
        auto q=_mm256_loadu_si256((const __m256i *)(raw+2));
        auto dst=exact+(k/64)*2048+(k%64)*16;
        _mm_storeu_si128((__m128i *)dst,_mm256_castsi256_si128(q));
        _mm_storeu_si128((__m128i *)(dst+1024),_mm256_extracti128_si256(q,1));
        // Signed comparisons include -128 and both magnitude boundaries.
        auto neg=_mm256_cmpgt_epi8(_mm256_setzero_si256(),q);
        auto mag=_mm256_or_si256(_mm256_cmpgt_epi8(q,_mm256_set1_epi8(52)),
                                 _mm256_cmpgt_epi8(_mm256_set1_epi8(-52),q));
        auto code=_mm256_or_si256(_mm256_and_si256(neg,_mm256_set1_epi8(2)),
                                  _mm256_and_si256(mag,_mm256_set1_epi8(1)));
        // Collapse planes j+16 and j+8 into j, independently in each byte.
        auto pair=_mm_or_si128(_mm256_castsi256_si128(code),
                               _mm_slli_epi16(_mm256_extracti128_si256(code,1),4));
        auto bytes=_mm_or_si128(pair,_mm_slli_epi16(_mm_srli_si128(pair,8),2));
        _mm_storel_epi64((__m128i *)(packed+8*k),bytes);
    }
}

namespace pi_issue_cl {
using H = void *;
using Write = int (WINAPI *)(H, H, unsigned, size_t, size_t, const void *, unsigned, const H *, H *);
using Launch = int (WINAPI *)(H, H, unsigned, const size_t *, const size_t *, const size_t *,
                              unsigned, const H *, H *);
using Read = int (WINAPI *)(H, H, unsigned, size_t, size_t, void *, unsigned, const H *, H *);
using Finish = int (WINAPI *)(H);
struct Step {
    H kernel;
    size_t global[2], local[2];
};
struct Plan {
    H queue, input, output, host;
    Write write;
    Launch launch;
    Read read;
    Finish finish;
    size_t rows;
    Step steps[6];
};

// The trunk owns hidden until the next forward. Just like the Python heads,
// use a nonblocking upload and a blocking winner read on the in-order queue.
extern "C" __declspec(dllexport) int pi_issue(const Plan *p, const float *hidden) {
    int rc = p->write(p->queue, p->input, 0, 0, p->rows*2048*sizeof(float), hidden, 0, nullptr, nullptr);
    if (rc) return rc;
    for (const auto &s : p->steps) {
        if (!s.kernel) break;
        rc = p->launch(p->queue, s.kernel, s.global[1]==1 ? 1 : 2, nullptr,
                       s.global, s.local, 0, nullptr, nullptr);
        if (rc) break;
    }
    if (!rc) rc = p->read(p->queue, p->output, 1, 0, p->rows*8, p->host, 0, nullptr, nullptr);
    if (rc) p->finish(p->queue); // Drain any pending upload before unwinding.
    return rc;
}
}
