// Inside a single GGML compute call only. The backend retains all command
// buffers until graph cleanup. A wait/signal or a fence ends the batch.
namespace fjord_batch {
static thread_local bool open;
static thread_local Handle queue;
static thread_local std::vector<Handle> pending;
static thread_local uint32_t recorded, submitted, groups;
static thread_local Handle projections[42];

static void mark(Handle cmd) {
    GGML_ASSERT(recorded<42);
    projections[recorded++]=cmd;
}

static int flush(Handle fence=nullptr) {
    if (pending.empty()) return 0;
    SubmitInfo info{{4},0,nullptr,nullptr,uint32_t(pending.size()),pending.data(),0,nullptr};
    int rc=dispatch(queue)->submit(queue,1,&info,fence);
    pending.clear();
    ++groups;
    return rc;
}

static int send(Dispatch &d,Handle q,uint32_t count,const SubmitInfo *infos,Handle fence) {
    bool plain=count && q==d.compute;
    for (uint32_t i=0;plain && i<count;++i) {
        const auto &s=infos[i];
        plain=s.count && !s.waits && !s.signals &&
              (!s.header.next || (s.header.next->type==1000207003 && !s.header.next->next));
    }
    if (!pending.empty() && (!plain || q!=queue)) {
        int rc=flush();
        if (rc) return rc;
    }
    const auto before=submitted;
    if (q==d.compute) for (uint32_t i=0;i<count;++i)
        for (uint32_t j=0;j<infos[i].count;++j)
            while (submitted<recorded && projections[submitted]==infos[i].commands[j]) ++submitted;
    const bool touched=before!=submitted;
    if (!plain || (!touched && pending.empty())) {
        if (touched) ++groups;
        return d.submit(q,count,infos,fence);
    }
    queue=q;
    for (uint32_t i=0;i<count;++i) {
        auto &s=infos[i];
        pending.insert(pending.end(),s.commands,s.commands+s.count);
    }
    return fence || submitted==42 ? flush(fence) : 0;
}
}
