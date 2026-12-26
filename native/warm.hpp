#pragma once
#include <atomic>
// Demand touches finish before GGML sees the row ids. Values stay in the
// original mapped tensor and are read by the normal GET_ROWS implementation.
namespace warm {
struct Slot {
    PTP_WORK work{};
    const volatile unsigned char *data;
    size_t bytes;
    std::atomic<int> *remaining{};
    static void CALLBACK touch(PTP_CALLBACK_INSTANCE,void *arg,PTP_WORK) {
        auto &s=*static_cast<Slot*>(arg);
        (void)s.data[0];
        (void)s.data[s.bytes-1];
        if(s.remaining) s.remaining->fetch_sub(1,std::memory_order_release);
    }
};
static Slot slots[144];
static double micros;
static unsigned count;
static void close() {
    for (auto &s: slots) if(s.work) { CloseThreadpoolWork(s.work);s.work=nullptr; }
}
}
#include "ahead.hpp"
void warm_rows(const ggml_tensor *table,const int32_t *idx,size_t n) {
    using namespace warm;
    if (!n || n>144 || !ggml_backend_buffer_is_host(table->buffer)) return;
    using clk=std::chrono::steady_clock;
    auto t=clk::now();
    bool miss=ahead::pending;
    if(ahead::consume(table,idx,n)) {
        micros+=ahead::elapsed(t);
        ++count;
        return;
    }
    for(size_t i=0;i<n;++i) {
        auto &s=slots[i];
        if (idx[i]<0 || idx[i]>=table->ne[1]) std::abort();
        s.data=static_cast<const unsigned char *>(table->data)+table->nb[1]*idx[i];
        s.bytes=table->nb[1];
        if(!s.work) s.work=CreateThreadpoolWork(Slot::touch,&s,nullptr);
        if(s.work) SubmitThreadpoolWork(s.work);
    }
    for(size_t i=0;i<n;++i)
        if (slots[i].work) WaitForThreadpoolWorkCallbacks(slots[i].work,FALSE);
    double us=ahead::elapsed(t);
    if(miss) ahead::stats.retry+=us;
    micros+=us;
    ++count;
}

void pair_rows(const ggml_tensor *table,const int32_t *idx,size_t n) {
    auto t=ahead::Clock::now();
    if(n>=32 && ahead::consume(table,idx,16,int(n/16)-1)) {
        warm::micros+=ahead::elapsed(t);
        warm_rows(table,idx+16,n-16);
    } else {
        ahead::pending=false;
        warm_rows(table,idx,n);
    }
}
