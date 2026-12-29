#pragma once
namespace ahead {
using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double,std::micro>(Clock::now()-start).count();
}
static llama_model *model;
static std::vector<int32_t> history;
static warm::Slot background[64];
static std::atomic<int> remaining{0};
static bool pending, decode;
static int guess, planned[64], heads;
static struct {
    unsigned issued,hits,misses,busy,mismatch,tails;
    double issue,hit_wait,miss_check,retry,tail;
} stats;
static Clock::time_point tail_start;
static void drain() {
    for(auto &s:background)
        if(s.work) WaitForThreadpoolWorkCallbacks(s.work,FALSE);
    pending=false;
}
static void close() {
    drain();
    for(auto &s:background) if(s.work) {
        CloseThreadpoolWork(s.work);
        s.work=nullptr;
    }
}
static int predict() {
    int n=int(history.size()), best=0, count=0, winner=-1;
    // This optional CPU prediction only needs the recent suffix.
    const int start=std::max(0,n-4096);
    int support=0;
    int candidates[4096];
    for(int k=n-2;k>=start;--k) {
        int l=0;
        while(k-l>=start && history[k-l]==history[n-1-l]) ++l;
        if(!l || l<best) continue;
        if(l>best) { best=l; count=0; }
        candidates[count++]=history[k+1];
    }
    for(int j=0;j<count;j++) {
        int votes=int(std::count(candidates,candidates+count,candidates[j]));
        if(votes>support) { support=votes; winner=candidates[j]; }
    }
    return winner;
}
static void issue(int known=-1) {
    auto t=Clock::now();
    // Each callback releases its slot after its last mapped read.
    if(remaining.load(std::memory_order_acquire)) {
        ++stats.busy;
        return;
    }
    guess=known>=0 ? known : predict();
    if(guess>=0) {
        auto &hp=model->hparams;
        auto table=model->per_layer_tok_embd;
        heads=int(hp.ple_n_heads);
        if(!table || heads<=0 || heads>64 ||
           heads!=(int(hp.ple_ngram_size)-1)*int(hp.ple_heads_per_ngram) ||
           !ggml_backend_buffer_is_host(table->buffer)) return;
        remaining.store(heads,std::memory_order_relaxed);
        uint64_t mix=uint64_t(guess)*hp.ple_layer_multipliers[0];
        bool cut=false;
        int h=0;
        for(int j=1;j<int(hp.ple_ngram_size);++j) {
            int tok=j<=int(history.size()) ? history[history.size()-j] : -1;
            cut=cut || tok<0 || tok==int(hp.ple_eos_token_id);
            mix ^= uint64_t(cut ? hp.ple_eos_token_id : tok)*hp.ple_layer_multipliers[j];
            for(int g=0;g<int(hp.ple_heads_per_ngram);++g,++h) {
                int row=int(mix%hp.ple_head_vocab_sizes[h]+hp.ple_head_offsets[h]);
                if(row<0 || row>=table->ne[1]) std::abort();
                planned[h]=row;
                auto &s=background[h];
                s.remaining=&remaining;
                s.data=static_cast<const unsigned char*>(table->data)+table->nb[1]*row;
                s.bytes=table->nb[1];
                if(!s.work) s.work=CreateThreadpoolWork(warm::Slot::touch,&s,nullptr);
                if(!s.work) std::abort();
                SubmitThreadpoolWork(s.work);
            }
        }
        pending=true;
        stats.issued++;
    }
    stats.issue+=elapsed(t);
}
static bool consume(const ggml_tensor *table,const int32_t *rows,size_t n,int lag=0) {
    if(!pending) return false;
    pending=false;
    auto t=Clock::now();
    bool hit=guess==history[history.size()-1-lag];
    if(hit && table==model->per_layer_tok_embd && n==size_t(heads) &&
       std::equal(rows,rows+n,planned)) {
        if(remaining.load(std::memory_order_acquire)) drain();
        ++stats.hits;
        stats.hit_wait+=elapsed(t);
        return true;
    }
    ++stats.misses;
    stats.mismatch+=hit;
    stats.miss_check+=elapsed(t);
    return false;
}
static void report() {
    auto &s=stats;
    fprintf(stderr,"[ahead] issued=%u hit=%u miss=%u row_mismatch=%u busy_skip=%u pending=%d "
        "issue_us/issued=%.2f hit_wait_us/hit=%.2f miss_join_us=0 miss_check_us/miss=%.2f "
        "demand_us/miss=%.2f tail_us/step=%.2f\n",
        s.issued,s.hits,s.misses,s.mismatch,s.busy,int(pending),
        s.issue/std::max(1u,s.issued),s.hit_wait/std::max(1u,s.hits),
        s.miss_check/std::max(1u,s.misses),s.retry/std::max(1u,s.misses),
        s.tail/std::max(1u,s.tails));
}
}
void ple_tail_begin() {
    if(!ahead::decode) return;
    ahead::tail_start=ahead::Clock::now();
    ++ahead::stats.tails;
    ahead::issue();
}
void ple_tail_end() {
    if(ahead::decode) ahead::stats.tail+=ahead::elapsed(ahead::tail_start);
}
