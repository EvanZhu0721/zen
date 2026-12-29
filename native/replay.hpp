#pragma once
extern int verify_width, verify_limit, context_window;
extern bool wide_verification;
#include "layer.hpp"
#include "ggml-alloc.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

extern bool replay_decode, verify_pair;
extern int draft_width;
void pi_read_complete();
void queue_hidden(ggml_backend_t gpu, ggml_tensor * t);

namespace {
struct Binding {
    ggml_tensor * tensor;
    ggml_tensor metadata;
    void * context;

    explicit Binding(ggml_tensor * t) : tensor(t), context(t->buffer ? t->buffer->context : nullptr) {
        std::memcpy(&metadata, t, sizeof metadata);
    }
    bool matches() const {
        return !std::memcmp(tensor, &metadata, sizeof metadata) &&
               (!tensor->buffer || tensor->buffer->context == context);
    }
};

struct Plan {
    ggml_backend_t gpu = nullptr;
    uint64_t uid = 0, epoch = 0;
    std::vector<ggml_tensor *> nodes;
    std::vector<Binding> bindings;
    replay_vk::Tape tape;
    ggml_backend_event_t event = nullptr;
    std::vector<Binding> destinations;
    bool disabled = false;

    void discard() {
        if (tape.complete() || event) ggml_backend_synchronize(gpu);
        if (event) ggml_backend_event_free(event);
        event = nullptr;
        tape.release();
        destinations.clear();
    }
    bool check_reads(ggml_backend_sched_t sched, int i, bool save) {
        const auto & next = sched->splits[i+1];
        size_t offset = 0;
        for (int j=0; j<next.n_inputs; ++j) {
            const auto & input = next.inputs[j];
            if (!ggml_backend_sched_split_input_requires_copy(sched, &input)) continue;
            for (auto t : {input.tensor, input.copy}) {
                if (save) destinations.emplace_back(t);
                if (offset >= destinations.size() || destinations[offset].tensor != t ||
                    !destinations[offset].matches()) return false;
                ++offset;
            }
        }
        return offset == destinations.size();
    }
    // The allocator assigns a new UID to each rebuilt split. Never dereference
    // old graph pointers until the UID and the ordered roots agree.
    bool matches(ggml_cgraph * g, uint64_t id) const {
        if (uid != id || int(nodes.size()) != g->n_nodes ||
            !std::equal(nodes.begin(), nodes.end(), g->nodes)) return false;
        for (const auto & b : bindings) if (!b.matches()) return false;
        return true;
    }
    void remember(ggml_cgraph * g, uint64_t id) {
        uid = id;
        disabled = false;
        tape = {};
        nodes.assign(g->nodes, g->nodes + g->n_nodes);
        epoch = replay_vk::buffer_epoch;
        auto operands = collect(nodes);
        bindings.clear();
        bindings.reserve(operands.size());
        for (auto t : operands) bindings.emplace_back(t);
    }
    static std::vector<ggml_tensor *> collect(const std::vector<ggml_tensor *> & nodes) {
        auto operands = nodes;
        for (auto t : nodes) {
            if (t->view_src) operands.push_back(t->view_src);
            for (auto src : t->src) if (src) {
                operands.push_back(src);
                if (src->view_src) operands.push_back(src->view_src);
            }
        }
        std::sort(operands.begin(), operands.end(), std::less<ggml_tensor *>());
        operands.erase(std::unique(operands.begin(), operands.end()), operands.end());
        return operands;
    }
    // Switching width rebuilds the GGML graph. Only inspect tensors reachable
    // from today's roots, never walk the previous graph through saved bindings.
    bool draft_matches(ggml_cgraph * g, uint64_t id) {
        if (epoch != replay_vk::buffer_epoch) return false;
        if (uid == id) return matches(g,id);
        if (int(nodes.size()) != g->n_nodes ||
            !std::equal(nodes.begin(),nodes.end(),g->nodes)) return false;
        auto live = collect(nodes);
        if (live.size() != bindings.size()) return false;
        for (size_t i=0;i<live.size();++i)
            if (live[i] != bindings[i].tensor || !bindings[i].matches()) return false;
        uid = id;
        return true;
    }
};

std::vector<Plan> plans, wide_plans, pair_plans, drafts[9];
struct DraftStats {
    unsigned warm=0, recorded=0, rejected=0, hits=0;
};
DraftStats draft_stats[9], trunk_stats[9];
unsigned long long warmed, recorded, rejected, hits, tail_hits, read_hits;

ggml_status compute_reusable(ggml_backend_t gpu, ggml_cgraph * g, int split, uint64_t uid, bool tail,
                             ggml_backend_sched_t sched, bool & read_done) {
    static const bool allowed = !std::getenv("GGML_VK_PERF_LOGGER") && !std::getenv("GGML_VK_KEEPALIVE") &&
                                !std::getenv("GGML_VK_SERIALIZE_SUBMISSIONS");
    if (!allowed || !uid || replay_vk::devices.empty())
        return ggml_backend_graph_compute_async(gpu, g);
    auto & bank = draft_width ? drafts[draft_width-1] : (verify_pair && verify_width == 8 ? wide_plans :
        verify_pair && verify_width == 2 && std::getenv("ZEN_PIN_PAIR") ? pair_plans : plans);
    auto & stats = draft_width ? draft_stats[draft_width-1] : trunk_stats[verify_width];
    if (int(bank.size()) <= split) bank.resize(split + 1);
    auto & p = bank[split];
    const bool fresh = !p.gpu;
    if (!p.gpu) p.gpu = ggml_backend_dev_init(gpu->device, nullptr);
    if (!p.gpu || p.gpu->device != gpu->device)
        return ggml_backend_graph_compute_async(gpu, g);

    // Complete any asynchronous host-to-device copies on the scheduler context.
    // ggml_vk_get_device caches one compute queue per physical device. The
    // reads immediately after this call issue a barrier and wait on that queue.
    {
        timing::Wait upload_timer;
        ggml_backend_synchronize(gpu);
    }
    bool same = draft_width ? p.draft_matches(g,uid) : p.matches(g,uid);
    const bool changed = !same || (p.event && !tail && !p.check_reads(sched, split, false));
    if (changed && fresh) {
        // Warm the independent scratch and descriptor pools once. Reallocation
        // can destroy buffers referenced by earlier commands of the first pass.
        p.discard();
        auto status = ggml_backend_graph_compute(p.gpu, g);
        if (status == GGML_STATUS_SUCCESS) p.remember(g, uid);
        ++stats.warm; if (!draft_width) ++warmed;
        return status;
    }
    if (changed) {
        p.discard();
        p.remember(g, uid);
    }
    if (p.disabled) return ggml_backend_graph_compute_async(gpu, g);
    if (p.tape.complete()) {
        if (!p.tape.run()) return GGML_STATUS_FAILED;
        read_done = p.event != nullptr;
        if (draft_width) {
            ++stats.hits;
            return GGML_STATUS_SUCCESS;
        }
        ++stats.hits;
        read_hits += read_done;
        ++hits;
        tail_hits += tail;
        return GGML_STATUS_SUCCESS;
    }

    // This dedicated backend is left untouched after recording. Its descriptor
    // sets and command pool remain valid until the graph changes or we exit.
    const auto before = replay_vk::buffer_epoch;
    replay_vk::recording = &p.tape;
    auto status = ggml_backend_graph_compute_async(p.gpu, g);
    if (before != replay_vk::buffer_epoch) p.tape.valid = false;
    if ((!tail || draft_width) && status == GGML_STATUS_SUCCESS && p.tape.complete()) {
        p.event = ggml_backend_event_new(gpu->device);
        if (p.event) {
            if (tail) {
                queue_hidden(p.gpu, g->nodes[g->n_nodes-1]);
            } else {
                p.check_reads(sched, split, true);
                queue_reads(sched, split, p.gpu);
            }
            p.tape.reading = true;
            ggml_backend_event_record(p.event, p.gpu);
        }
    }
    replay_vk::recording = nullptr;
    if (!draft_width) replay_vk::cache::end_recording();
    if (status != GGML_STATUS_SUCCESS || !p.tape.complete() || !p.matches(g, uid) ||
        (p.event && !p.tape.finish_reads())) {
        ggml_backend_synchronize(p.gpu);
        p.discard();
        if (changed && status == GGML_STATUS_SUCCESS) {
            // This evaluation already produced its output. Use the settled
            // storage for the normal capture attempt on the next evaluation.
            p.remember(g, uid);
            ++stats.warm; if (!draft_width) ++warmed;
            return status;
        }
        p.disabled = true;
        ++stats.rejected; if (!draft_width) ++rejected;
    } else {
        read_done = p.event != nullptr;
        ++stats.recorded; if (!draft_width) ++recorded;
    }
    return status;
}
}

void pi_drop_wide_plans() {
    for (auto * bank : {&wide_plans, &pair_plans}) {
        for (auto & p : *bank) if (p.gpu) {
            p.discard();
            ggml_backend_free(p.gpu);
        }
        bank->clear();
    }
}

void replace_compute(ggml_backend_sched_t sched) {
    pi_drop_wide_plans();
    for (auto & p : plans) {
        p.discard();
        p.nodes.clear();
        p.bindings.clear();
        p.uid = 0;
        p.disabled = false;
    }
    replay_vk::cache::saved.clear();
    ggml_backend_sched_reset(sched);
    ggml_gallocr_free(sched->galloc);
    sched->galloc = ggml_gallocr_new_n(sched->bufts, sched->n_backends);
}

void reset_draft_replay() {
    for (auto & bank : drafts) for (auto & p : bank) {
        p.discard();
        p.uid = 0;
        p.nodes.clear();
        p.bindings.clear();
    }
    for (auto & s : draft_stats) s = {};
}
extern "C" __declspec(dllexport) void report_draft() {
    for (int i=0;i<2;++i) {
        auto & s = draft_stats[i];
        std::fprintf(stderr,"[draft vk] width=%d warm=%u recorded=%u rejected=%u split_hits=%u\n",
                     i+1,s.warm,s.recorded,s.rejected,s.hits);
    }
}
extern "C" __declspec(dllexport) unsigned pi_replay_count(int width, int counter) {
    if (width < 1 || width > 8) return 0;
    const auto & s = trunk_stats[width];
    return counter == 0 ? s.warm : counter == 1 ? s.recorded : counter == 2 ? s.rejected : s.hits;
}
void release_replay() {
    pi_drop_wide_plans();
    reset_draft_replay();
    for (auto & bank : drafts) {
        for (auto & p : bank) if (p.gpu) ggml_backend_free(p.gpu);
        bank.clear();
    }
    for (auto & p : plans) if (p.gpu) {
        p.discard();
        ggml_backend_free(p.gpu);
    }
    plans.clear();
    std::fprintf(stderr, "Vulkan replay: devices=%zu warm=%llu recorded=%llu rejected=%llu hits=%llu tail=%llu read_hits=%llu\n",
                 replay_vk::devices.size(), warmed, recorded, rejected, hits, tail_hits, read_hits);
}

// All Pi draft calls are serial. Keep only the split execution state private.
// The allocator, its last node placements and the prefill buffers stay together.
struct PiDraftExec {
    ggml_backend_sched saved{};
    static constexpr int capacity = 1031;
    ggml_bitset_t used[(capacity+31)/32];
    ggml_tensor * keys[capacity], * copies[capacity*GGML_SCHED_MAX_BACKENDS];
    int backend[capacity];
    bool required[capacity];
    alignas(64) char arena[512*1024];

    PiDraftExec() {
        saved.hash_set = {capacity, used, keys};
        saved.hv_tensor_backend_ids = backend;
        saved.hv_tensor_copies = copies;
        saved.hv_tensor_requires_copy = required;
        saved.context_buffer = arena;
        saved.context_buffer_size = sizeof arena;
        saved.splits_capacity = 16;
        saved.splits = static_cast<ggml_backend_sched_split *>(
            std::calloc(saved.splits_capacity, sizeof(ggml_backend_sched_split)));
    }
    ~PiDraftExec() {
        ggml_free(saved.ctx);
        for (int i=0; i<saved.splits_capacity; ++i) std::free(saved.splits[i].inputs);
        std::free(saved.splits);
    }
};
static PiDraftExec * pi_exec[9];
void pi_free_exec() {
    for (auto & e : pi_exec) { delete e; e = nullptr; }
}
void pi_swap_exec(ggml_backend_sched_t s, int i) {
    if (!pi_exec[i]) pi_exec[i] = new PiDraftExec;
    auto & p = pi_exec[i]->saved;
    std::swap(s->is_reset, p.is_reset);
    std::swap(s->is_alloc, p.is_alloc);
    std::swap(s->hash_set, p.hash_set);
    std::swap(s->hv_tensor_backend_ids, p.hv_tensor_backend_ids);
    std::swap(s->hv_tensor_copies, p.hv_tensor_copies);
    std::swap(s->hv_tensor_requires_copy, p.hv_tensor_requires_copy);
    std::swap(s->ctx, p.ctx);
    std::swap(s->context_buffer, p.context_buffer);
    std::swap(s->context_buffer_size, p.context_buffer_size);
    std::swap(s->splits, p.splits);
    std::swap(s->n_splits, p.n_splits);
    std::swap(s->splits_capacity, p.splits_capacity);
    s->n_prefetched = 0;
}
size_t pi_workspace(ggml_backend_sched_t s) {
    size_t bytes = 0;
    for (int i=0; i<s->n_backends; ++i) bytes += ggml_gallocr_get_buffer_size(s->galloc, i);
    return bytes;
}

bool pi_capacity_ok(int width) {
    for (auto n : replay_vk::cache::capacities) if (n < 8u*width) return false;
    return true;
}
