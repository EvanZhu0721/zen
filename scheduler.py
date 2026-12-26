"""Select the b13171 GGML functions linked into the local scheduler."""


def between(text, first, after):
    start = text.index(first)
    return text[start:text.index(after, start)]


def scheduler_base(src):
    backend = (src / "ggml-backend.cpp").read_text(encoding="utf8")
    core = (src / "ggml.c").read_text(encoding="utf8")
    view = between(core, "struct ggml_cgraph ggml_graph_view(", "void ggml_graph_cpy(")
    structure = between(backend, "static bool ggml_is_view_op(",
                        "static void ggml_backend_sched_split_inputs_grow(")
    helpers = between(backend, "static struct ggml_tensor * ggml_backend_sched_split_input_copy(",
                      "static void ggml_backend_sched_graph_inputs_grow(")
    compute = between(backend, "static bool ggml_backend_sched_copy_input(",
                      "ggml_backend_sched_t ggml_backend_sched_new(")
    entry = between(backend, "enum ggml_status ggml_backend_sched_graph_compute_async(",
                    "void ggml_backend_sched_synchronize(")
    alloc = between(backend, "static bool ggml_backend_sched_alloc_splits(", "// returns true if the copy is reading")
    wrap = between(backend, "bool ggml_backend_sched_reserve(", "enum ggml_status ggml_backend_sched_graph_compute(")
    return "\n".join([view, structure, helpers, compute, entry]) + alloc + wrap
