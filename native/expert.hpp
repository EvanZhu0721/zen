#include "expert.inc"
namespace inline_q8 {
static H layout48, up_op, down_op, glu_op;
static bool precise_gate;
static U wide;
static thread_local U expands, glu_hits;
static thread_local bool use_glu;
static std::unordered_map<H,bool> modules, pipes;
static thread_local U pc[12], hits;
static thread_local H pending;

// A Q8_1 preallocation can have the same byte extent as an F32 input.
// Check the type behind binding 1 before allowing substitution.
static bool match(const Module &m) {
    static const bool enabled=std::getenv("ZEN_PIER_MOE")!=nullptr;
    if (!enabled) return false;
    auto w=m.code;
    bool q6=false, ids=false;
    size_t k=5;
    for (; k<m.size/4 && (w[k]&65535)!=54; k+=w[k]>>16) {
        if(w[k]!=((4u<<16)|71)) continue;
        q6 |= w[k+2]==6 && w[k+3]==210;
        ids |= w[k+2]==33 && w[k+3]==5;
    }
    if(!q6 || !ids) return false;
    std::vector<U> link(w[3]), input(w[3]);
    for(size_t j=5;j<k;j+=w[j]>>16) {
        auto a=w+j;
        switch(a[0]&65535) {
        case 71: if(a[2]==33 && a[3]==1) input[a[1]]=1; break;
        case 22: if(a[2]==32) link[a[1]]=1; break;
        case 23: if(link[a[2]]==1) link[a[1]]=1; break;
        case 29: if(link[a[2]]==1) link[a[1]]=2; break;
        case 30: if(a[0]>>16==3 && link[a[2]]==2) link[a[1]]=3; break;
        case 32: if(link[a[3]]==3) link[a[1]]=4; break;
        case 59: if(input[a[2]] && link[a[1]]==4) return true; break;
        }
    }
    return false;
}

static void init() {
    if(!std::getenv("ZEN_PIER_MOE")) return;
    precise_gate=std::getenv("ZEN_PIER_GLU")!=nullptr;
    if(!dev.dot) {
        std::fprintf(stderr,"[inline-q8] device integer dot disabled\n");
        return;
    }
    // Match the native matvec ID layout. hot::native has a 124-byte range.
    U range[]={32,0,48};
    layout48=make("vkCreatePipelineLayout",Layout{{30},0,1,&native_dsl,1,range});
    up_op=kernel(q8_expand,layout48);
    down_op=kernel(q8_reduce,layout48);
}
static void close() {
    if(glu_op) call("vkDestroyPipeline",device,glu_op,nullptr);
    glu_op=nullptr;
    if(!layout48) return;
    for(auto p:{up_op,down_op}) call("vkDestroyPipeline",device,p,nullptr);
    call("vkDestroyPipelineLayout",device,layout48,nullptr);
    layout48=up_op=down_op=nullptr;
}

// Called after the ordinary six-binding ID checks, including the shape
// and ID pitch checks. Keep the existing mapped IDs, loaders and fences.
static void select(const Saved &s) {
    if (!active || !layout48 || s.bank-banks>=14) return;
    const bool down=s.side==2;
    const U rows=paired ? U(verify_width) : 1u;
    if(pc[0]!=(down?512u:2048u) || pc[9]!=(down?8u:1u) ||
       pc[5]!=pc[0]*pc[9] || pc[6]!=8*pc[3] || s.r[0].size!=bytes ||
       s.r[1].size!=4ull*rows*pc[5] || s.r[1].offset%4 ||
       s.r[2].size!=4ull*rows*pc[6] || (pc[7] && s.r[3].size<32)) return;
    std::lock_guard<std::mutex> guard(causal::lock);
    if(pipes.count(pipeline)) pending=down ? down_op : up_op;
}
}
