// Included inside replay_vk::cache after write_set(). No decode descriptors
// or cache metadata are updated here. Every trial tail is synchronized.
static void discard(Buffer &);
namespace fjord {
#include "fjord.inc"
struct Scratch {
    int32_t ids[32];
    block_q8_K x[32], hidden[64];
    float pair[2][16384], act[16384];
#if FJORD_AUDIT
    float input[8192], delivered[98304];
#endif
};
static_assert(sizeof(block_q8_K)==292 && sizeof(block_q6_K)==210);
static_assert(offsetof(Scratch,pair)==7040*4 && offsetof(Scratch,act)==39808*4);
#if FJORD_AUDIT
static_assert(offsetof(Scratch,delivered)==64384*4);
#endif
struct State {
    H sets[3];
    Range ids, input;
    U sides, rows[3];
};
static State layers[14];
static Buffer workspace;
static_assert(sizeof(Scratch)%256==0);
static H sets, quant, both, down, copy, readout;
static U wide, validated;
static H suppressed;
static Z tails, single, submits, loans, checked, blocks, activations;

// Use the linked GGML CPU kernel for the one-time SIMD probe and audit.
static void cpu_glu(float *dst,const float *gate,const float *up,int n) {
    auto ctx=ggml_init({1024*1024,nullptr,false});
    auto a=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,n);
    auto b=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,n);
    std::memcpy(a->data,gate,n*4);
    std::memcpy(b->data,up,n*4);
    auto y=ggml_swiglu_split(ctx,a,b);
    auto g=ggml_new_graph_custom(ctx,16,false);
    ggml_build_forward_expand(g,y);
    check(ggml_graph_compute_with_ctx(ctx,g,1),"fjord CPU GLU");
    std::memcpy(dst,y->data,n*4);
    ggml_free(ctx);
}

static void init() {
    float a[16],b[16],y[16];
    std::fill_n(a,16,-4.f);
    std::fill_n(b,16,1.f);
    cpu_glu(y,a,b,16);
    U value;
    std::memcpy(&value,y,4);
    wide=value==0xbd9357d1u;
    inline_q8::wide=wide;
    GGML_ASSERT(wide || value==0xbd9357d2u);
    U sizes[]={7,13*42};
    sets=make("vkCreateDescriptorPool",Pool{{33},0,42,1,sizes});
    workspace=buffer(14*sizeof(Scratch),32,FJORD_AUDIT ? 6 : 1);
    for (auto &s:layers) {
        Sets alloc{{34},sets,1,&native_dsl};
        for (auto &set:s.sets) HOT_CHECK(AllocateDescriptorSets,device,&alloc,&set);
    }
    quant=kernel(pack,hot::native);
    both=kernel(expand,hot::native);
    down=kernel(reduce,hot::native);
    copy=kernel(publish,hot::native);
#if FJORD_AUDIT
    readout=kernel(capture,hot::native);
#endif
    std::fprintf(stderr,"[fjord] audit=%d wide=%u bytes=%zu\n",FJORD_AUDIT,wide,14*sizeof(Scratch));
}

static void begin() {
    GGML_ASSERT(!recording && !active && !paired && seeded_width==4 && dev.compute);
    if (!sets) init();
    for (auto &s:layers) {
        s.sides=0;
        std::fill_n(s.rows,3,0u);
    }
    fjord_batch::recorded=fjord_batch::submitted=fjord_batch::groups=0;
    validated=0;
    fjord_active=true;
}

static void record(H cmd,const Saved &s) {
    auto &b=*s.bank;
    U layer=U(&b-banks);
    auto &state=layers[layer];
    U side=s.side, row=fjord_pc[10];
    const bool last=side==2;
    GGML_ASSERT(!suppressed && row==state.rows[side] && row<4);
    ++state.rows[side];
    suppressed=cmd;
    if (row) return; // native matvec would dispatch once per token
    GGML_ASSERT(fjord_pc[0]==(last?512u:2048u) && fjord_pc[9]==(last?8u:1u) &&
                fjord_pc[5]==fjord_pc[0]*fjord_pc[9] && fjord_pc[6]==8*fjord_pc[3] &&
                !fjord_pc[7] && s.r[0].size==bytes && s.r[1].size==16ull*fjord_pc[5] &&
                s.r[2].size==16ull*fjord_pc[6] && s.r[5].size==4ull*(3*row_stride+8));
    bool first=!state.sides;
    if (first) {
        state.ids=s.r[5];
        state.input=s.r[1];
    }
    GGML_ASSERT(hot::same(state.ids,s.r[5]) && (last ? state.sides==3 :
                (state.sides<3 && hot::same(state.input,s.r[1]))));
    state.sides|=1u<<side;
    fjord_batch::mark(cmd);

    const bool restoring=b.slots.buf==staged.buf;
    if (restoring && first) ++loans;
    // Never bind a borrowed slot range, even for a shader branch that
    // won't dereference it. The host mirror is stable during restoration.
    const Z span=capacities[&b-banks]*stride;
    Range r[]={{b.source,last?2*bytes:0,last?bytes:2*bytes},
               {b.slots.buf,last?2*span:0,last?span:2*span},
               {b.meta.buf,0,13312},{workspace.buf,(&state-layers)*sizeof(Scratch),sizeof(Scratch)},s.r[1],s.r[2],s.r[5]};
    if (restoring) r[1]=r[0];
    H set=state.sets[side];
    write_set(set,7,r);
    U pc[]={row_stride,side,U(restoring),wide};
    issue(dev.vkCmdPushConstants,cmd,hot::native,32u,0u,U(sizeof pc),pc);
    issue(dev.vkCmdBindDescriptorSets,cmd,1u,hot::native,0u,1u,&set,0u,nullptr);
    auto run=[&](H p,U x,U y=1,U z=1) {
        sync(cmd,2048,2048,96,96);
        issue(dev.vkCmdBindPipeline,cmd,1u,p);
        dev.run_dispatch(cmd,x,y,z);
    };
    if (first) {
        run(quant,32);
        run(both,64,32,2);
    } else if (last) {
        run(quant,64);
        run(down,256,32);
    } else run(copy,256);
#if FJORD_AUDIT
    run(readout,last?1024:256);
    sync(cmd,2048,16384,64,8192);
#endif
}

static bool skip(H cmd,U y,U z) {
    if (!suppressed) return false;
    GGML_ASSERT(cmd==suppressed && y==8 && z==1);
    suppressed={};
    return true;
}

static ggml_status compute(ggml_backend_t backend,ggml_cgraph *g) {
    if (ggml_backend_dev_type(backend->device)!=GGML_BACKEND_DEVICE_TYPE_GPU)
        return ggml_backend_graph_compute_async(backend,g);
    // Only replace the split SwiGLU triplet. A model using an intervening
    // bias, clamp, or scale must never silently consume the cached pair.
    for (int i=0;i<g->n_nodes;++i) {
        auto d=g->nodes[i];
        if (d->op!=GGML_OP_MUL_MAT_ID || d->src[0]->type!=GGML_TYPE_Q6_K ||
            d->ne[0]!=2048 || d->src[0]->ne[2]!=256) continue;
        int layer=fjord_down(d->src[0]);
        if (layer<0) continue;
        auto x=d->src[1];
        GGML_ASSERT(x->op==GGML_OP_GLU && ggml_get_glu_op(x)==GGML_GLU_OP_SWIGLU &&
                    x->src[0] && x->src[1] && x->src[0]->op==GGML_OP_MUL_MAT_ID &&
                    x->src[1]->op==GGML_OP_MUL_MAT_ID && x->src[0]->src[1]==x->src[1]->src[1] &&
                    x->src[0]->src[2]==d->src[2] && x->src[1]->src[2]==d->src[2] &&
                    !ggml_backend_buffer_is_host(x->src[0]->src[1]->buffer) &&
                    !ggml_backend_buffer_is_host(d->src[2]->buffer));
        validated|=1u<<layer;
    }
    fjord_batch::open=true;
    auto rc=ggml_backend_graph_compute_async(backend,g);
    fjord_batch::open=false;
    check(fjord_batch::flush(),"fjord submit");
    return rc;
}

#if FJORD_AUDIT
static void compare(U layer,const char *what,const void *a,const void *b,size_t n) {
    auto x=static_cast<const unsigned char *>(a), y=static_cast<const unsigned char *>(b);
    if (!std::memcmp(x,y,n)) return;
    size_t i=0;
    while (x[i]==y[i]) ++i;
    std::fprintf(stderr,"[fjord] mismatch layer=%u field=%s byte=%zu cpu=%02x vk=%02x\n",
                 layer,what,i,x[i],y[i]);
    std::fflush(stderr);
    std::abort();
}
static void audit(U l) {
    auto &s=static_cast<const Scratch *>(workspace.map)[l];
    auto pack_row=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q6_K)->vec_dot;
    block_q8_K q[64]{};
    pack_row(s.input,q,8192);
    compare(l,"input Q8",q,s.x,sizeof(s.x));
    std::vector<float> ref(98304), act(16384);
    for (U side=0;side<3;++side) {
        if (side==2) {
            cpu_glu(act.data(),ref.data(),ref.data()+16384,16384);
            compare(l,"SwiGLU",act.data(),s.act,sizeof(s.act));
            std::memset(q,0,sizeof q);
            pack_row(act.data(),q,16384);
            compare(l,"down Q8",q,s.hidden,sizeof(s.hidden));
            blocks+=96;
            activations+=16384;
        }
        U k=side==2 ? 512 : 2048, width=1048576/k;
        auto out=ref.data()+side*16384;
        for (int i=0;i<32;++i) {
            auto id=s.ids[i];
            GGML_ASSERT(id>=-1 && id<256);
            if (id<0) continue;
            auto w=banks[l].host[side]+stride*id;
            auto x=q+(side==2?i:i/8)*(k/256);
            for (U j=0;j<width;++j)
                dot(k,out+i*width+j,0,w+j*(k/256)*210,0,x,0,1);
        }
        compare(l,side==0?"gate":side==1?"up":"down",out,s.delivered+side*16384,width*32*4);
        checked+=32*width;
    }
}
#endif
static void end(bool ok) {
    fjord_active=false;
    if (!ok) { suppressed=nullptr; return; }
    GGML_ASSERT(!suppressed && validated==0x3fffu && fjord_batch::recorded==42 && fjord_batch::submitted==42);
    for (U i=0;i<14;++i) {
        GGML_ASSERT(layers[i].sides==7);
        for (U rows:layers[i].rows) GGML_ASSERT(rows==4);
#if FJORD_AUDIT
        audit(i);
#endif
    }
    ++tails;
    submits+=fjord_batch::groups;
    single+=fjord_batch::groups==1;
}
static void close() {
    std::fprintf(stderr,"[fjord] tails=%llu layers=%llu loan_mirror=%llu single=%llu submits=%llu checked_f32=%llu blocks=%llu act=%llu\n",
                 tails,14*tails,loans,single,submits,checked,blocks,activations);
    if (!sets) return;
    call("vkDestroyDescriptorPool",device,sets,nullptr);
    for (H p:{quant,both,down,copy,readout}) if (p) call("vkDestroyPipeline",device,p,nullptr);
    discard(workspace);
    sets=nullptr;
}
}
