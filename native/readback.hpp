#include <cstdio>

static unsigned long long batches, reads;

// Each destination is the very same pinned host allocation GGML would fill.
// The CPU backend is synchronous. Its last use of this memory has finished.
static bool can_batch(ggml_backend_sched_t sched, int i) {
    if (!sched->callback_eval || sched->n_copies != 1 || i+1 >= sched->n_splits) return false;
    auto gpu = sched->backends[sched->splits[i].backend_id];
    const auto & next = sched->splits[i+1];
    auto cpu = sched->backends[next.backend_id];
    if (!gpu->iface.get_tensor_async || cpu->iface.synchronize ||
        ggml_backend_dev_type(cpu->device) != GGML_BACKEND_DEVICE_TYPE_CPU ||
        ggml_backend_dev_type(gpu->device) != GGML_BACKEND_DEVICE_TYPE_GPU) return false;
    int count = 0;
    for (int j=0; j<next.n_inputs; ++j) {
        const auto & input = next.inputs[j];
        if (!ggml_backend_sched_split_input_requires_copy(sched, &input)) continue;
        auto t = input.tensor;
        if (!input.copy || !input.copy->buffer || !ggml_backend_buffer_is_host(input.copy->buffer) ||
            !t->buffer || ggml_backend_buffer_is_host(t->buffer) ||
            ggml_backend_sched_get_tensor_backend(sched, t) != gpu ||
            !ggml_are_same_layout(t, input.copy)) return false;
        ++count;
    }
    return count > 0;
}

static void queue_reads(ggml_backend_sched_t sched, int i, ggml_backend_t gpu = nullptr) {
    if (!gpu) gpu = sched->backends[sched->splits[i].backend_id];
    const auto & next = sched->splits[i+1];
    for (int j=0; j<next.n_inputs; ++j) {
        const auto & input = next.inputs[j];
        if (!ggml_backend_sched_split_input_requires_copy(sched, &input)) continue;
        auto t = input.tensor;
        ggml_backend_tensor_get_async(gpu, t, input.copy->data, 0, ggml_nbytes(t));
        ++reads;
    }
    ++batches;
}

void report_reads() {
    std::fprintf(stderr, "CPU expert readbacks: %llu tensors in %llu batches\n", reads, batches);
}
