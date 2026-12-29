#pragma once
#include <cstdio>
#include <cstdlib>
namespace cache {
using namespace replay_vk;
#include "kernels.inc"
#include "many.inc"
#include "prior.hpp"
#include "cuts.hpp"
static uint32_t capacities[31];
using U=uint32_t;
using H=Handle;
using Z=uint64_t;
struct Memory { U count; struct {U flags,heap;} type[32]; U heaps; Z rest[32]; };
struct BufferInfo { Header h; U flags; Z size; U usage,mode,count; const U *families; };
struct Requirements { Z size,align; U mask; };
struct Allocate { Header h; Z size; U type; };
struct Buffer { H buf,mem; void *map; };
struct Binding { U binding,type,count,stage; H samplers; };
struct SetLayout { Header h; U flags,count; Binding *bindings; };
struct Layout { Header h; U flags,count; H *sets; U ranges; H push; };
struct Pool { Header h; U flags,sets,count; U *sizes; };
struct Sets { Header h; H pool; U count; H *layouts; };
struct Range { H buffer; Z offset,size; };
struct Write { Header h; H set; U binding,start,count,type; H images; Range *buffers; H views; };
struct Module { Header h; U flags; Z size; const U *code; };
struct Stage { Header h; U flags,stage; H module; const char *entry; H spec; };
struct Compute { Header h; U flags; Stage stage; H layout,base; int index; };
struct CmdPool { Header h; U flags,family; };
struct Commands { Header h; H pool; U level,count; };
struct Barrier { Header h; U src,dst; };
struct Copy { Z src,dst,size; };
static_assert(sizeof(Compute)==96 && sizeof(Write)==64 && sizeof(Memory)==520);
static Dispatch dev;
static Memory props;
static H device, layout, desc, pool, native_dsl, choose, choose_wide, choose_one, many8p, many256p, gather, gather_down, stream, part[2];
static constexpr U count=31, fixed_slots=0;
static constexpr Z stride=860160, bytes=256*stride;
static thread_local int target=-1;
static constexpr int draft_target=-2;
static constexpr Z draft_size=432ull<<20;
static_assert(2*bytes==(420ull<<20) && 2*bytes<=draft_size);
static Buffer draft_pages;
static std::unique_ptr<uint8_t[]> draft_copy;
static Z draft_bulks, draft_restores;

template<class R=void,class... A> static R call(const char *name,A... a){
    auto p=reinterpret_cast<R(*)(A...)>(dev.lookup(device,name));
    return p(a...);
}
static void check(int code,const char *name){
    if(code) { std::fprintf(stderr,"[hot] %s failed %d\n",name,code); std::abort(); }
}
#define HOT_CHECK(name,...) check(call<int>("vk" #name,__VA_ARGS__),#name)
template<class T> static H make(const char *name,T info) {
    H handle{};
    check(call<int>(name,device,&info,nullptr,&handle),name);
    return handle;
}

// This layer only shares the host mirror and the two-page loan buffer.
static int create_shared(H d, const BufferInfo *info, const void *cb, H *out) {
    auto q=dispatch(d);
    auto next=reinterpret_cast<decltype(&create_shared)>(q->lookup(d,"vkCreateBuffer"));
    if ((!((target==draft_target && info->size==draft_size) || (target>=0 && info->size>=3*bytes)) || !q->extra.h.type)) return next(d,info,cb,out);
    U families[]={q->family,q->extra.family};
    auto copy=*info;
    copy.usage|=1u;
    copy.mode=1;
    copy.count=2;
    copy.families=families;
    return next(d,&copy,cb,out);
}

static Buffer buffer(Z size,U usage,U flags) {
    Buffer b{};
    U families[]={dev.family,dev.extra.family};
    BufferInfo info{{12},0,size,usage};
    if (dev.extra.h.type && flags==7 && size>=2*bytes) {
        info.mode=1;
        info.usage|=2u;
        info.count=2;
        info.families=families;
    }
    b.buf=make("vkCreateBuffer",info);
    Requirements r;
    call("vkGetBufferMemoryRequirements",device,b.buf,&r);
    U best=~0u;
    for(U j=0;j<props.count;j++) {
        U bits=props.type[j].flags;
        if(!(r.mask&(1u<<j)) || (bits&flags)!=flags) continue;
        if(best==~0u) best=j;
        if(flags==1 ? !(bits&2) : (bits&8)) {best=j;break;}
    }
    if(best==~0u) check(-1,"memory type");
    b.mem=make("vkAllocateMemory",Allocate{{5},r.size,best});
    HOT_CHECK(BindBufferMemory,device,b.buf,b.mem,Z(0));
    if(flags&2) HOT_CHECK(MapMemory,device,b.mem,Z(0),size,0u,&b.map);
    return b;
}
template<size_t N> static H kernel(const U (&code)[N], H pl=layout){
    H module=make("vkCreateShaderModule",Module{{16},0,sizeof(code),code});
    Compute info{{29},0,{{18},0,32,module,"main"},pl,nullptr,-1};
    H pipeline;
    HOT_CHECK(CreateComputePipelines,device,nullptr,1u,&info,nullptr,&pipeline);
    call("vkDestroyShaderModule",device,module,nullptr);
    return pipeline;
}
template<class... A> static void issue(Proc fn,A... args) {
    reinterpret_cast<void(*)(A...)>(fn)(args...);
}
static void sync(H cmd,U from,U to,U src,U dst) {
    Barrier m{{46},src,dst};
    issue(dev.vkCmdPipelineBarrier,cmd,from,to,0u,1u,&m,0u,nullptr,0u,nullptr);
}

struct Bank {
    H bulk[3]{}, load[3]{}, checkpoint_load{};
    Range checkpoint_ids{};
    U checkpoint_stride{};
    H source{}, memory{}, transfer{}, native[3]{}, transfer8{}, native8[3]{}, transfer2{}, native2[3]{};
    void *mapped{};
    const char *host[3]{};
    Buffer slots{}, meta{};
    U recorded{};
};
static Bank banks[count];
static Buffer staged;
static U loan;
static H load_bulk;
struct Saved {
    Bank *bank;
    U side, size;
    Range r[6];
};
static std::unordered_map<H,Saved> saved;
static std::unordered_map<H,H> dsl;
static thread_local H pipeline, pushed;
static thread_local U row_stride;
static U seeded_width, tail_banks, tail_sides;
static thread_local bool paired;
static thread_local bool eligible, active;
#include "mask.hpp"

namespace hot {
static H store, native;
using Ranges = std::array<Range,11>;
static thread_local std::unordered_map<H,Ranges> buffers;
static thread_local H bound, scan;
static thread_local U seen, copied;
static thread_local bool delta, candidate, aligned;
struct Counts {
    U scans, params, sets, ranges, alias, candidates, hits[4], gates, missed, partial;
};
static thread_local Counts count;

// The backend can reuse descriptor writes from the warm pass. Remember only
// the scan and the three possible destination sizes of its four store nodes.
static void remember(const Write &w) {
    buffers.erase(w.set);
    if (w.type!=7 || !w.buffers) return;
    auto r=w.buffers;
    if (w.count!=11 && (w.count!=2 || (r[1].size!=32768 && r[1].size!=65536 &&
        r[1].size!=131072 && r[1].size!=512 && r[1].size!=1024))) return;
    std::copy_n(r,w.count,buffers[w.set].begin());
}

static bool layout_matches(const Ranges &r) {
    ++count.sets;
    const U n=verify_width, capacity=r[7].size/8192;
    if ((capacity!=4 && capacity!=8) || capacity<n ||
        r[1].size!=(2*n-1)*8192 || r[2].size!=(2*n-1)*16384 ||
        r[3].size!=128*n || r[4].size!=128*n ||
        r[7].size!=8192*capacity || r[8].size!=16384*capacity || r[9].size!=256*capacity) return false;
    ++count.ranges;
    if (r[5].buffer!=r[6].buffer || r[5].offset!=r[6].offset+16384*n) return false;
    ++count.alias;
    return true;
}

static void push(U off,U size,const void *data) {
    bound=nullptr;
    delta=candidate=false;
    if (off || !recording || !active || !paired || (verify_width!=4 && verify_width!=8)) return;
    const U n = verify_width;
    U p[31];
    if (size==sizeof p) {
        std::memcpy(p,data,sizeof p);
        if (p[0]==32 && p[1]==n && p[2]==1) ++count.scans;
        delta=p[0]==32 && p[1]==n && p[2]==1 && p[3]==4096*n && p[7]==128 &&
              p[8]==4096 && p[10]==128 && p[11]==8192 && p[13]==1 && p[14]==32 &&
              p[16]==16 && p[19]==1 && (p[20]==4 || p[20]==8) && p[20]>=n && p[21]==1 &&
              p[22]==128 && p[23]==2048 && p[25]==128 && p[26]==4096 &&
              p[28]==1 && p[29]==32;
        if (delta) ++count.params;
    } else if (size==120 && scan) {
        std::memcpy(p,data,size);
        // Narrow writes into a larger replay buffer target a flat view.
        candidate=(p[0]==2048*n || p[0]==4096*n || p[0]==32*n) &&
                  (p[9]==p[0] || (p[9]==128 && p[9]*p[10]*p[11]==p[0]));
        aligned=!p[17];
    }
}

static bool same(const Range &a,const Range &b) {
    return a.buffer==b.buffer && a.offset==b.offset && a.size==b.size;
}
static bool dispatch_store(H cmd) {
    // The optimizer may put independent work between these copies. In
    // particular, gate and beta share a base and can land in separate groups.
    if (!candidate && !delta) return false;
    auto it=buffers.find(bound);
    if (scan && candidate && aligned && it!=buffers.end()) {
        auto &r=buffers.at(scan);
        auto &copy=it->second;
        // Qwen4exp's output sigmoid can run between the scan and beta.
        // Its result looks like a V copy but writes outside the cache.
        const U n=verify_width;
        if (copy[0].size==((n-1)*12288+4096)*4 && copy[1].size==16384*n &&
            copy[1].buffer!=r[7].buffer && copy[1].buffer!=r[8].buffer && copy[1].buffer!=r[9].buffer) {
            ++count.gates;
            return false;
        }
        ++count.candidates;
        for (U side=0;side<4;++side) {
            auto dst=r[side<2 ? 7+side : 9];
            // A narrow round uses the beginning of each capacity-sized array.
            dst.size=r[side+1].size;
            if (side==0) dst.size=8192*n;
            if (side==1) dst.size=16384*n;
            if (side==3) dst.offset+=r[9].size/2;
            if ((seen&(1u<<side)) || !same(copy[0],r[1+side]) || !same(copy[1],dst)) continue;
            // Use the original scan set after GGML's read->write barrier.
            // Leave the graph and allocation lifetimes of all stores intact.
            if (!seen) {
                issue(dev.vkCmdBindPipeline,cmd,1u,store);
                issue(dev.vkCmdBindDescriptorSets,cmd,1u,native,0u,1u,&scan,0u,nullptr);
                dev.run_dispatch(cmd,97u*(n/4),1u,1u);
            }
            ++count.hits[side];
            seen|=1u<<side;
            if (seen==15) { scan=nullptr; ++copied; }
            return true;
        }
    }
    // A different copy layout can split the copies. Order any remaining
    // native stores after the combined write, then stop suppressing copies.
    if (candidate) ++count.missed;
    if (scan && seen) { ++count.partial; sync(cmd,2048,2048,64,64); }
    scan=delta && it!=buffers.end() && it->second[7].buffer && layout_matches(it->second) ? bound : nullptr;
    seen=0;
    return false;
}
static void report() {
    if (!active || !paired || (verify_width!=4 && verify_width!=8)) return;
    if (scan && seen) ++count.partial;
    std::fprintf(stderr,"[hot] %s %u state stores width=%d scans=%u params=%u sets=%u ranges=%u alias=%u "
                 "candidates=%u K/V/G/B=%u/%u/%u/%u gates=%u missed=%u partial=%u\n",
                 copied && copied==count.scans && !count.partial ? "fused" : "matched",
                 copied,verify_width,count.scans,count.params,count.sets,count.ranges,count.alias,count.candidates,
                 count.hits[0],count.hits[1],count.hits[2],count.hits[3],count.gates,count.missed,count.partial);
    count={};
}
}


// Only the explicitly scoped full-bank mirrors use ordinary coherent host
// memory. The original GGML buffer and its descriptors remain usable even
// for graphs that cannot be replayed.
static int allocate(H d,const Allocate *a,const void *cb,H *result) {
    auto ctx=dispatch(d);
    auto alloc=reinterpret_cast<decltype(&allocate)>(ctx->lookup(d,"vkAllocateMemory"));
    // GGML owns this allocation. Never substitute a different memory type.
    if (target==draft_target && d==device && a->size==draft_size) {
        int rc=alloc(d,a,cb,result);
        if (!rc && (props.type[a->type].flags&7u)==7u) draft_pages.mem=*result;
        return rc;
    }
    if (target<0 || a->size<3*bytes) return alloc(d,a,cb,result);
    dev=*ctx;
    device=d;
    reinterpret_cast<void(*)(H,Memory*)>(next_instance(instance,"vkGetPhysicalDeviceMemoryProperties"))(dev.physical,&props);
    U host=~0u;
    for (U i=0;i<props.count;i++) {
        auto flags=props.type[i].flags;
        if ((flags&7u)==6u) {
            host=i;
            if (flags&8u) break;
        }
    }
    if(host==~0u) return -2;
    auto b=*a;
    b.type=host;
    int rc=alloc(d,&b,cb,result);
    if (!rc) banks[target].memory=*result;
    if (!target) std::fprintf(stderr,"[cache] host type %u flags %x requested %u size %llu rc %d\n",host,props.type[host].flags,a->type,a->size,rc);
    return rc;
}
static int map_memory(H d,H mem,Z off,Z size,U flags,void **ptr) {
    auto ctx=dispatch(d);
    auto next=reinterpret_cast<decltype(&map_memory)>(ctx->lookup(d,"vkMapMemory"));
    int rc=next(d,mem,off,size,flags,ptr);
    if (!rc && target==draft_target && d==device && !off &&
        mem==draft_pages.mem && size>=2*bytes) draft_pages.map=*ptr;
    if (!rc && target>=0 && off==0 && mem==banks[target].memory) banks[target].mapped=*ptr;
    return rc;
}
static int bind_memory(H d,H buf,H mem,Z offset) {
    auto ctx=dispatch(d);
    auto bind=reinterpret_cast<decltype(&bind_memory)>(ctx->lookup(d,"vkBindBufferMemory"));
    int rc=bind(d,buf,mem,offset);
    if (!rc && target==draft_target && d==device && !offset &&
        mem==draft_pages.mem) draft_pages.buf=buf;
    if (!rc && target>=0 && !offset && mem==banks[target].memory) banks[target].source=buf;
    return rc;
}
static int create_dsl(H d,const SetLayout *info,const void *cb,H *out) {
    auto ctx=dispatch(d);
    int rc=reinterpret_cast<decltype(&create_dsl)>(ctx->lookup(d,"vkCreateDescriptorSetLayout"))(d,info,cb,out);
    // GGML shares a single 12-operand + IQ-table layout across all pipelines.
    if(!rc && info->count==13 && info->bindings[0].type==7) dsl[d]=*out;
    return rc;
}
static void update(H d,U n,const Write *w,U copies,const void *copy) {
    auto ctx=dispatch(d);
    reinterpret_cast<decltype(&update)>(ctx->vkUpdateDescriptorSets)(d,n,w,copies,copy);
    if(d!=device || !pool) return;
    for(U i=0;i<n;++i) {
        auto &a=w[i];
        if(a.binding || a.start) continue;
        hot::remember(a);
        saved.erase(a.set);
        if(a.type!=7 || (a.count!=6 && a.count!=5) || !a.buffers) continue;
        auto &weight=a.buffers[0];
        if(weight.offset%bytes || weight.offset>=3*bytes) continue;
        for(auto &b:banks) if(b.source==weight.buffer) {
            auto &s=saved[a.set];
            s.bank=&b;
            s.side=U(weight.offset/bytes);
            s.size=a.count;
            std::copy_n(a.buffers,a.count,s.r);
            break;
        }
    }
}
static void push(H cmd,H l,U stages,U off,U size,const void *data) {
    if (drive::skip(cmd,stages,off,size,data)) return;
    auto ctx=dispatch(cmd);
    inline_q8::use_glu=false;
    U args[27], rows=paired?U(verify_width):1u;
    if(inline_q8::precise_gate && active && !off && size==sizeof args &&
       stages==32 && inline_q8::expands==2u*rows) {
        std::memcpy(args,data,sizeof args);
        const U *p=args;
        if(p[0]==4096u*rows && p[1]==512 && p[2]==512 && p[3]==2 &&
           p[6]==1 && p[7]==512 && p[8]==4096 && p[10]==1 && p[11]==512 && p[12]==4096 &&
           p[14]==1 && p[15]==512 && p[16]==4096 && p[18]==8 && p[19]==rows) {
            if (!inline_q8::glu_op) inline_q8::glu_op=kernel(expert_glu,l);
            inline_q8::use_glu=true;
            inline_q8::expands=0;
            args[4]=inline_q8::wide;
            data=args;
        }
    }
    reinterpret_cast<decltype(&push)>(ctx->vkCmdPushConstants)(cmd,l,stages,off,size,data);
    hot::push(off,size,data);
    inline_q8::pending=nullptr;
    pushed=cmd;
    eligible=false;
    if((!active && !pi_checkpoint_tail) || off || size!=48) return;
    U p[12];
    std::memcpy(p,data,sizeof p);
    std::memcpy(inline_q8::pc,p,sizeof p);
    if (fjord_active) std::memcpy(fjord_pc,p,sizeof p);
    eligible=(p[0]==2048 || p[0]==512) && p[1]==p[0] && p[2]==p[0] &&
             p[3]*p[0]==1048576 && p[4]==1048576 && (p[7]==0 || p[7]==4) &&
             p[8]==8 && (p[9]==1 || p[9]==8) && ((paired || pi_checkpoint_tail) ? p[10]<verify_width && (p[11]==8 || p[11]==256) : !p[10]);
    row_stride=(paired || pi_checkpoint_tail) ? p[11] : 0;
    if (eligible && recording && paired && (verify_width==4 || (verify_width==8 && !std::getenv("ZEN_TEST_DRIVE_OFF"))) &&
        stages==32 && !p[10] && p[5]==p[0]*p[9] && p[6]==8*p[3])
        drive::cols=p[0];
}
static void bind_pipeline(H cmd,U point,H p) {
    if (drive::drop) return;
    auto ctx=dispatch(cmd);
    if(point==1)p=causal::choose_pipeline(cmd,p);
    reinterpret_cast<decltype(&bind_pipeline)>(ctx->vkCmdBindPipeline)(cmd,point,p);
    if((active || pi_bulk || pi_checkpoint_tail) && point==1) pipeline=p;
}
static H new_set(H l) {
    H out{};
    Sets s{{34},pool,1,&l};
    HOT_CHECK(AllocateDescriptorSets,device,&s,&out);
    return out;
}
static void write_set(H set,U n,Range *r) {
    Write w{{35},set,0,0,n,7,nullptr,r};
    issue(dev.vkUpdateDescriptorSets,device,1u,&w,0u,nullptr);
}
static void discard(Buffer &);

// Keep individual descriptors, indirect offsets, and mapped addresses. Vulkan 1.1.
static H metadata_memory;
static bool share_metadata() {
    struct Query { Header h; H buffer; };
    struct Dedicated { Header h; U preferred, required; };
    struct Result { Header h; Requirements r; };
    auto query=reinterpret_cast<void(*)(H,const Query*,Result*)>(
        dev.lookup(device,"vkGetBufferMemoryRequirements2"));
    if (!query) return false;
    Z size=0, at[count];
    U mask=~0u;
    for (U i=0; i<count; ++i) {
        H h=banks[i].meta.buf=make("vkCreateBuffer",BufferInfo{{12},0,13312,32|256});
        Query in{{1000146000},h};
        Dedicated dedicated{{1000127000}};
        Result out{{1000146003,&dedicated.h}};
        query(device,&in,&out);
        if (dedicated.required) return false;
        mask&=out.r.mask;
        at[i]=(size+out.r.align-1)&~(out.r.align-1);
        size=at[i]+out.r.size;
    }
    U type=~0u;
    for(U i=0;i<props.count;i++) {
        U flags=props.type[i].flags;
        if (!(mask&(1u<<i)) || (flags&7)!=7) continue;
        if (type==~0u) type=i;
        if (flags&8) {type=i;break;}
    }
    if(type==~0u) return false;
    metadata_memory=make("vkAllocateMemory",Allocate{{5},size,type});
    void *base=nullptr;
    HOT_CHECK(MapMemory,device,metadata_memory,Z(0),size,0u,&base);
    for(U i=0;i<count;++i) {
        auto &b=banks[i].meta;
        b.mem=metadata_memory;
        b.map=static_cast<char*>(base)+at[i];
        HOT_CHECK(BindBufferMemory,device,b.buf,b.mem,at[i]);
    }
    std::fprintf(stderr,"[sprig] %u maps in %llu bytes\n",count,size);
    return true;
}

static void create_metadata() {
    if (!share_metadata()) for (auto &b:banks) {
        if (b.meta.buf) call("vkDestroyBuffer",device,b.meta.buf,nullptr);
        b.meta=buffer(13312,32|256,7);
    }
}
static void release_metadata() {
    if (!metadata_memory) {
        for (auto &b:banks) discard(b.meta);
        return;
    }
    call("vkUnmapMemory",device,metadata_memory);
    for (auto &b:banks) {
        call("vkDestroyBuffer",device,b.meta.buf,nullptr);
        b.meta={};
    }
    call("vkFreeMemory",device,metadata_memory,nullptr);
    metadata_memory=nullptr;
}


namespace lead {
struct Transfer { H cmd,available,ready,hits; };
static Transfer jobs[count];
static H queue,commands;
static Buffer tiles;
static bool enabled;
static Z page;
static H previous_input,producer;
static U expected;
static Z issued,used;
struct Edge { U launch,join; };
static std::unordered_map<H,Edge> marks;
static U outstanding;
static H up_load;

struct Up {
    H cmd, released;
    U blocks, cold;
};
static Up up[count];
static U width;
static Z paired_loads, full_loads, up_blocks;

// At 512 rows budget ~2.72 ms plus ~3.75 ms per intervening resident
// layer, at 34 us/block. Debit the entire gate copy before selecting up.
static void plan_up(U i, const bool *cold, U *mask) {
    auto &u=up[i];
    const U gap=q6_layout::layers[i]-q6_layout::layers[i-1]-1;
    const U room=width*(80+110*gap)/512;
    u.cold=U(std::count(cold,cold+256,true));
    if(room<u.cold+16) return;
    const U budget=room-u.cold;
    const U bit=1u<<i;
    if(budget>=u.cold) {
        for(U e=0;e<256;++e) if(cold[e]) mask[e]|=bit;
    } else {
        U selected=0;
        for(U e:prior[i]) if(cold[e]) {
            mask[e]|=bit;
            if(++selected==budget) break;
        }
    }
    Copy runs[128];
    U n=0;
    for(U e=0;e<256;) {
        if(!(mask[e]&bit)) { ++e; continue; }
        U first=e++;
        while(e<256 && (mask[e]&bit)) ++e;
        runs[n++]={bytes+first*stride,(1-i%2)*bytes+first*stride,(e-first)*stride};
        u.blocks+=e-first;
    }
    if(!n) return;
    BeginInfo begin{{42},0,nullptr};
    check(dev.begin(u.cmd,&begin),"begin up");
    call("vkCmdCopyBuffer",u.cmd,banks[i].source,staged.buf,n,runs);
    HOT_CHECK(EndCommandBuffer,u.cmd);
}


static void init() {
    if(!dev.extra.h.type || dev.family==dev.extra.family || !dev.compute ||
       capacities[loan]*3<512) return;
    call("vkGetDeviceQueue2",device,&dev.extra,&queue);
    check(dev.set_data(device,queue),"queue loader data");
    commands=make("vkCreateCommandPool",CmdPool{{39},2,dev.extra.family});
    up_load=kernel(fjord_up,hot::native);
    // Identity tile list for the original compose shader. No route prediction.
    tiles=buffer(513*sizeof(U),32,7);
    auto p=static_cast<U*>(tiles.map);
    p[0]=256;
    for(U e=0;e<256;++e) { p[2*e+1]=e; p[2*e+2]=1; }
    _mm_sfence();
    for(U i=1;i<count;++i) {
        if(i==loan) continue;
        auto &t=jobs[i];
        t.available=make("vkCreateSemaphore",FenceInfo{{9},0});
        t.ready=make("vkCreateSemaphore",FenceInfo{{9},0});
        Commands alloc{{40},commands,0,1};
        HOT_CHECK(AllocateCommandBuffers,device,&alloc,&t.cmd);
        check(dev.set_data(device,t.cmd),"command loader data");
        auto &b=banks[i];
        bool borrowed=b.slots.buf==staged.buf;
        Range ranges[]={{b.source,0,bytes},{b.slots.buf,0,capacities[i]*stride},
                        {b.meta.buf,0,13312},{staged.buf,(i%2)*bytes,bytes},
                        {tiles.buf,0,513*sizeof(U)}};
        if(borrowed) ranges[1]=ranges[0];
        H set=new_set(native_dsl);
        write_set(set,5,ranges);
        t.hits=set;
        auto &u=up[i];
        u.released=make("vkCreateSemaphore",FenceInfo{{9},0});
        HOT_CHECK(AllocateCommandBuffers,device,&alloc,&u.cmd);
        check(dev.set_data(device,u.cmd),"up command loader data");
    }
}

// Meta lives in coherent memory. Previous verification is synchronized
// before start() and no step mutates these maps until the current bulk ends.
__attribute__((target("avx2")))
static void read_slots(U *dst, const U *src) {
    // The first word of the expert table is a sentinel at offset 64.
    // MOVNTDQA can fetch a line of write-combined ReBAR memory at a time.
    for (U j=64; j<328; j+=8) {
        auto v=_mm256_stream_load_si256(reinterpret_cast<const __m256i*>(src+j));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst+j), v);
    }
}
static void record_dma() {
    U mask[256]={};
    for (U i=1;i<count;++i) {
        auto &t=jobs[i];
        if (!t.cmd) continue;
        auto &b=banks[i];
        BeginInfo begin{{42},0,nullptr};
        check(dev.begin(t.cmd,&begin),"begin DMA");
        const U *p=static_cast<const U*>(b.meta.map);
        alignas(32) U local[328];
        if (true && !(reinterpret_cast<uintptr_t>(p)&31)) {
            read_slots(local,p);
            p=local;
        }
        Copy copies[256];
        bool cold[256]={};
        U n=0;
        for (U e=0;e<256;) {
            if (p[65+e]) {++e;continue;}
            U start=e++;
            while(e<256 && !p[65+e]) ++e;
            if(width) std::fill(cold+start,cold+e,true);
            copies[n++]={start*stride,(i%2)*bytes+start*stride,(e-start)*stride};
        }
        if (n) call("vkCmdCopyBuffer",t.cmd,b.source,staged.buf,n,copies);
        HOT_CHECK(EndCommandBuffer,t.cmd);
        up[i].blocks=0;
        if(width) plan_up(i,cold,mask);
    }
    if(width) {
        // Identity compose reads only the count and odd words (expert IDs).
        // Keep bit 0 set. Bits 1..30 authorize skipping exactly one up copy.
        auto ids=static_cast<U*>(tiles.map);
        for(U e=0;e<256;++e) ids[2*e+2]=1u|mask[e];
        _mm_sfence();
    }
}

// The DMA engine and the compute queue write disjoint expert ranges.
// The page's previous reader is finished before either copy starts.
static void fill_hits(H cmd) {
    auto it=marks.find(cmd);
    if (it==marks.end() || !it->second.launch) return;
    auto &t=jobs[it->second.launch];
    issue(dev.vkCmdBindPipeline,cmd,1u,load_bulk);
    issue(dev.vkCmdBindDescriptorSets,cmd,1u,hot::native,0u,1u,&t.hits,0u,nullptr);
    dev.run_dispatch(cmd,5,256,1);
}
static void start(int rows) {
    enabled=true && queue && rows>=384;
    if(!enabled) return;
    width=(true) ? U(rows) : 0;
    record_dma();
    expected=0;
    page=0;
    previous_input=producer=nullptr;
    marks.clear();
}
// A bank's down reads the same page as its first projection. The other page
// is free once its second input has finished on the main queue.
static bool record(H cmd,U i,U side,bool first,bool second) {
    if(first) {
        page=(i%2)*bytes;
        if(!expected) return false;
        U target=expected;
        expected=0;
        if(producer==cmd) { marks[cmd].launch=0; return false; }
        marks[cmd].join=target;
        if(target!=i || side!=0) return false;
        ++used;
        return true;
    }
    if(second) previous_input=cmd;
    if(side==2 && cmd!=previous_input && i+1<count && jobs[i+1].cmd) {
        producer=cmd;
        marks[cmd].launch=expected=i+1;
    }
    return false;
}
static void join() {
    U stage=65536; // ALL_COMMANDS
    SubmitInfo wait{{4},1,&jobs[outstanding].ready,&stage,0,nullptr,0,nullptr};
    check(dev.submit(dev.compute,1,&wait,nullptr),"lead wait");
    outstanding=0;
}

// The old up page is free before down. Down still reads the old gate
// page. Submit both binary releases around the unmodified GGML info.
static void launch_pair(U i,const SubmitInfo &down,H fence) {
    auto &t=jobs[i];
    auto &u=up[i];
    SubmitInfo compute[]={
        {{4},0,nullptr,nullptr,0,nullptr,1,&t.available},
        down,
        {{4},0,nullptr,nullptr,0,nullptr,1,&u.released}
    };
    check(dev.submit(dev.compute,3,compute,fence),"release both pages");
    U stage=4096;
    SubmitInfo dma[]={
        {{4},1,&t.available,&stage,1,&t.cmd,0,nullptr},
        {{4},1,&u.released,&stage,1,&u.cmd,1,&t.ready}
    };
    // The final signal covers both copies in SDMA submission order.
    check(dev.submit(queue,2,dma,nullptr),"gate and up");
    outstanding=i;
    ++issued;
    ++paired_loads;
    full_loads+=u.blocks==u.cold;
    up_blocks+=u.blocks;
}

static void launch(U i) {
    auto &t=jobs[i];
    SubmitInfo signal{{4},0,nullptr,nullptr,0,nullptr,1,&t.available};
    check(dev.submit(dev.compute,1,&signal,nullptr),"page free");
    U stage=4096;
    SubmitInfo copy{{4},1,&t.available,&stage,1,&t.cmd,1,&t.ready};
    check(dev.submit(queue,1,&copy,nullptr),"lead copy");
    outstanding=i;
    ++issued;
}
// GGML emits one command buffer per SubmitInfo. Preserve its timeline data,
// order and final fence even when many infos arrive in a single call.
static int submit(U n,const SubmitInfo *infos,H fence) {
    U begin=0;
    for(U j=0;j<n;++j) {
        auto &s=infos[j];
        if(!s.count) continue;
        check(s.count!=1,"unexpected GGML submit width");
        H cmd=s.commands[0];
        if(cmd==previous_input) previous_input=nullptr;
        if(cmd==producer) producer=nullptr;
        auto it=marks.find(cmd);
        if(it==marks.end()) continue;
        auto edge=it->second;
        marks.erase(it);
        if(j>begin) check(dev.submit(dev.compute,j-begin,infos+begin,nullptr),"lead prefix");
        begin=j;
        if(edge.join) {
            check(outstanding!=edge.join,"lead order");
            join();
        }
        if(edge.launch) {
            check(outstanding!=0,"page still in use");
            if(up[edge.launch].blocks) {
                begin=j+1;
                launch_pair(edge.launch,s,begin==n ? fence : nullptr);
                if(begin==n) return 0;
            } else launch(edge.launch);
        }
    }
    return dev.submit(dev.compute,n-begin,infos+begin,fence);
}
static void finish(bool success) {
    if(!enabled) return;
    if(success) check(!marks.empty(),"missing compute submission");
    if(outstanding) {
        join();
        HOT_CHECK(QueueWaitIdle,dev.compute);
    }
    enabled=false;
}
static void close() {
    std::fprintf(stderr,"[lead] queue=%d issued=%llu used=%llu\n",int(queue!=nullptr),issued,used);
    if(!queue) return;
    HOT_CHECK(QueueWaitIdle,queue);
    std::fprintf(stderr,"[fjordrow] paired=%llu full=%llu blocks=%llu\n",paired_loads,full_loads,up_blocks);
    call("vkDestroyPipeline",device,up_load,nullptr);
    for(auto &u:up) if(u.cmd) {
        call("vkDestroySemaphore",device,u.released,nullptr);
        u={};
    }
    call("vkDestroyCommandPool",device,commands,nullptr);
    for(auto &t:jobs) if(t.cmd) {
        for(auto sem:{t.available,t.ready}) call("vkDestroySemaphore",device,sem,nullptr);
        t={};
    }
    discard(tiles);
    queue=nullptr;
}
}

static bool lead::intercept(H q) { return enabled && q==dev.compute; }
#include "fjord.hpp"
static void bind_sets(H cmd,U point,H l,U first,U n,const H *values,U dyn,const U *offsets) {
    auto ctx=dispatch(cmd);
    if (drive::drop) return;
    auto bind=reinterpret_cast<decltype(&bind_sets)>(ctx->vkCmdBindDescriptorSets);
    if (point==1 && n==1 && !first && !dyn && ctx->device==device) hot::bound=values[0];
    if(pi_bulk && staged.buf && pipeline && !active && point==1 && n==1 && !first && !dyn && ctx->device==device) {
        auto it=saved.find(values[0]);
        if(it!=saved.end() && it->second.size==5 && it->second.r[0].size==bytes) {
            auto s=it->second;
            auto &b=*s.bank;
            U bit=1u<<s.side;
            if(!(b.recorded & bit)) {
                b.recorded|=bit;
                U cap=capacities[&b-banks];
                // The two input projections have identical routing. Stage the
                // other while the first executes, then stage down into page 0.
                bool pair = capacities[loan]*3>=512;
                bool first_part = b.recorded==bit;
                bool second_part = b.recorded==3;
                bool early=pair && lead::enabled &&
                    lead::record(cmd,U(&b-banks),s.side,first_part,second_part);
                Z front=pair && lead::enabled ? lead::page : 0;
                bool borrowing = b.slots.buf==staged.buf;
                auto prepare = [&](U side,Z at,U grid) {
                    const U i=U(&b-banks);
                    const bool paired_up=first_part && early && side==1 && lead::up[i].blocks;
                    const bool masked=paired_up && lead::up[i].blocks!=lead::up[i].cold;
                    Range in[6]={{b.source,side*bytes,bytes},{b.slots.buf,side*stride*cap,stride*cap},
                                {b.meta.buf,0,13312},{staged.buf,at,bytes},s.r[4]};
                    if(borrowing) in[1]=in[0];
                    H copy=b.load[side];
                    if(masked) in[5]={lead::tiles.buf,0,513*sizeof(U)};
                    write_set(copy,masked?6:5,in);
                    bind(cmd,1,hot::native,0,1,&copy,0,nullptr);
                    issue(dev.vkCmdBindPipeline,cmd,1u,masked?lead::up_load:load_bulk);
                    if(paired_up && !masked) grid=5; // transfer's resident-only compose
                    dev.run_dispatch(cmd,grid,masked?257+i:(borrowing?257u:256u),1u);
                };
                sync(cmd,2048,2048,96,96);
                if (lead::enabled && s.side==2) lead::fill_hits(cmd);
                if (!pair || (first_part && !early)) {
                    prepare(s.side,front,7);
                    sync(cmd,2048,2048,96,96);
                }
                if (pair && s.side<2) {
                    if(first_part) prepare(1-s.side,bytes-front,1);
                    else prepare(2,front,1);
                }
                issue(dev.vkCmdBindPipeline,cmd,1u,pipeline);
                s.r[0]={staged.buf,(pair&&second_part)?bytes-front:front,bytes};
                write_set(b.bulk[s.side],s.size,s.r);
                return bind(cmd,point,l,0,1,&b.bulk[s.side],0,nullptr);
            }
        }
    }
    if((!active && !pi_checkpoint_tail) || !eligible || cmd!=pushed || point!=1 || n!=1 || first || dyn ||
       !pipeline || ctx->device!=device) return bind(cmd,point,l,first,n,values,dyn,offsets);
    auto it=saved.find(values[0]);
    if(it==saved.end() || it->second.size!=6) return bind(cmd,point,l,first,n,values,dyn,offsets);
    auto s=it->second;
    auto &b=*s.bank;
    if (fjord_active && &b-banks<14) {
        fjord::record(cmd,s);
        return;
    }
    const bool tail = pi_checkpoint_tail;
    if (tail) {
        // Never touch the bank being restored on another thread. Require
        // four real ID rows and one common route for gate, up and down.
        const auto ids = s.r[5];
        if (recording || seeded_width!=4 || b.slots.buf==banks[loan].slots.buf ||
            capacities[&b-banks]<32 || s.r[0].size!=bytes ||
            ids.size!=4ull*(3*row_stride+8))
            return bind(cmd,point,l,first,n,values,dyn,offsets);
        if (!b.recorded) {
            b.checkpoint_ids=ids;
            b.checkpoint_stride=row_stride;
            ++tail_banks;
        } else if (ids.buffer!=b.checkpoint_ids.buffer || ids.offset!=b.checkpoint_ids.offset ||
                   row_stride!=b.checkpoint_stride)
            return bind(cmd,point,l,first,n,values,dyn,offsets);
        if (!(b.recorded & (1u<<s.side))) ++tail_sides;
    }
    if(!tail) inline_q8::select(s);
    auto native_sets = tail ? b.bulk : paired && verify_width==8 ? b.native8 : paired && verify_width==2 && b.transfer2 ? b.native2 : b.native;
    H loader = tail ? b.checkpoint_load : paired && verify_width==8 ? b.transfer8 : paired && verify_width==2 && b.transfer2 ? b.transfer2 : b.transfer;
    U capacity=capacities[&b-banks];
    // Bound the loader to this graph's ID view, even if the allocation is padded.
    const U rows=row_stride ? U(verify_width) : 1u;
    const Z id_bytes=4ull*((rows-1)*row_stride+8);
    if (rows>8 || capacity<8*rows || s.r[5].size<id_bytes)
        return bind(cmd,point,l,first,n,values,dyn,offsets);
    s.r[5].size=id_bytes;
    if(b.recorded&(1u<<s.side)) return bind(cmd,point,l,0,1,&native_sets[s.side],0,nullptr);
    if(!b.recorded) {
        Range inputs[]={{b.source,0,3*bytes},{b.slots.buf,0,3*capacity*stride},{b.meta.buf,0,13312},s.r[5]};
        write_set(loader,4,inputs);
        bind(cmd,1,layout,0,1,&loader,0,nullptr);
        issue(dev.vkCmdBindPipeline,cmd,1u,!row_stride ? choose_one : verify_width>2 ? (row_stride==8 ? many8p : many256p) : row_stride==8 ? choose : choose_wide);
        dev.run_dispatch(cmd,1u,1u,1u);
        sync(cmd,2048,2050,64,97);
        if(paired && (verify_width==4 || verify_width==8) && s.side<2) {
            issue(dev.vkCmdBindPipeline,cmd,1u,part[s.side]);
            dev.run_dispatch(cmd,210u,1u,1u);
            sync(cmd,2048,2048,64,32);
            issue(dev.vkCmdBindPipeline,cmd,1u,part[1-s.side]);
            dev.run_dispatch(cmd,42u,1u,1u);
        } else {
            issue(dev.vkCmdBindPipeline,cmd,1u,gather);
            issue(dev.vkCmdDispatchIndirect,cmd,b.meta.buf,Z(24*4));
            sync(cmd,2048,2048,64,32);
            issue(dev.vkCmdBindPipeline,cmd,1u,gather_down);
            issue(dev.vkCmdDispatchIndirect,cmd,b.meta.buf,Z(27*4));
        }
        issue(dev.vkCmdBindPipeline,cmd,1u,pipeline);
    } else if(paired && (verify_width==4 || verify_width==8) && s.side<2 && b.recorded<4) {
        sync(cmd,2048,2048,64,32);
        bind(cmd,1,layout,0,1,&loader,0,nullptr);
        issue(dev.vkCmdBindPipeline,cmd,1u,stream);
        dev.run_dispatch(cmd,42u,1u,1u);
        issue(dev.vkCmdBindPipeline,cmd,1u,pipeline);
    }
    if(s.side==2) sync(cmd,2048,2048,64,32);
    b.recorded|=1u<<s.side;
    s.r[0]={b.slots.buf,s.side*capacity*stride,capacity*stride};
    s.r[5]={b.meta.buf,3072,id_bytes};
    write_set(native_sets[s.side],6,s.r);
    bind(cmd,1,l,0,1,&native_sets[s.side],0,nullptr);
}

static void select_pages() {
    if (capacities[loan]*3<512 || !draft_copy) return;
    const bool use_draft=bool(true);
    if (use_draft) ++draft_bulks;
    auto next=use_draft ? draft_pages : banks[loan].slots;
    if (next.buf==staged.buf) return;
    staged=next;
    // All previous work has completed. The next record_dma() re-records
    // copies, but the compute hits descriptor was created once at init.
    for (U i=1;i<count;++i) if (auto set=lead::jobs[i].hits) {
        Range dst{staged.buf,(i%2)*bytes,bytes};
        Write w{{35},set,3,0,1,7,nullptr,&dst,nullptr};
        issue(dev.vkUpdateDescriptorSets,device,1u,&w,0u,nullptr);
    }
}
static void begin_step(bool one, bool pair) {
    if (pi_bulk) select_pages();
    hot::scan=nullptr; hot::copied=0;
    drive::batch=nullptr;
    drive::drop=false;
    drive::up=drive::down=drive::saved=drive::cols=0;
    inline_q8::pending=nullptr;
    inline_q8::hits=inline_q8::expands=inline_q8::glu_hits=0;
    paired=pair;
    active=one;
    for(auto &b:banks) b.recorded=0;
    eligible=false;
    pushed=pipeline=nullptr;
}
static void end_recording() {
    if (active && paired && (verify_width==4 || verify_width==8))
        std::fprintf(stderr,"[drive] gate+up=%u down=%u saved=%u width=%d\n",
                     drive::up,drive::down,drive::saved,verify_width);
    if(active) std::fprintf(stderr,"[inline-q8] projection rows=%u/%u\n",
                            inline_q8::hits,42u*(paired ? U(verify_width) : 1u));
    if(inline_q8::precise_gate && active) std::fprintf(stderr,"[expert-glu] %u/14\n",inline_q8::glu_hits);
    hot::report();
    U layers=0;
    for(auto &b:banks) layers+=b.recorded==7;
    std::fprintf(stderr,"[cache] recorded %u/%u complete layers, descriptors=%zu\n",layers,count,saved.size());
}
static void seed(int il,int side,const void *data) {
    U capacity=capacities[il];
    auto dst=static_cast<char *>(banks[il].slots.map)+side*capacity*stride;
    auto src=banks[il].host[side]=static_cast<const char *>(data);
    for(U j=0;j<capacity;++j) std::memcpy(dst+j*stride,src+prior[il][capacity-1-j]*stride,stride);
}
static void reset_cache(bool initial=false) {
    seeded_width=verify_limit;
    for(U i=0;i<count;++i) {
        auto &b=banks[i];
        U capacity=capacities[i];
        auto p=static_cast<U *>(b.meta.map);
        // Metadata stays in logical order. The three projections share one
        // physical permutation, constant until the next reset. Index zero
        // preserves the scalar route's invalid-ID sentinel.
        U physical[185];
        physical[0] = ~0u;
        if (initial) {
            for (U j=0; j<capacity; ++j) physical[j+1]=j;
        } else {
            U resident[257]={}, owners[184];
            bool taken[184]={};
            std::memcpy(owners,p+321,capacity*sizeof(U));
            std::memcpy(physical+1,p+2881,capacity*sizeof(U));
            for (U j=1; j<=capacity; ++j) {
                const U owner=owners[j-1];
                if (!owner || owner>256) std::abort();
                resident[owner]=physical[j]+1;
            }
            // Reserve *all* hits before overwriting any vacated slot.
            for (U j=1; j<=capacity; ++j) {
                const U found=resident[prior[i][capacity-j]+1];
                physical[j]=found-1;
                if (found) taken[found-1]=true;
            }
            U next=0;
            for (U j=1; j<=capacity; ++j) if (physical[j]==~0u) {
                while (taken[next]) ++next;
                physical[j]=next++;
                for (U s=0; s<3; ++s)
                    std::memcpy(static_cast<char *>(b.slots.map)+(s*capacity+physical[j])*stride,
                                b.host[s]+prior[i][capacity-j]*stride,stride);
            }
        }
        std::memset(p,0,13312);
        std::memcpy(p+2880,physical,(capacity+1)*sizeof(U));
        p[35]=capacity;
        p[36]=1+fixed_slots;
        for(U j=0;j<capacity;++j) {
            p[65+prior[i][capacity-1-j]]=j+1;
            p[321+j]=prior[i][capacity-1-j]+1;
        }
    }
}
// Include Vulkan padding in each pending bank.
static Z required(U capacity) {
    H buf=make("vkCreateBuffer",BufferInfo{{12},0,3*capacity*stride,32});
    Requirements r;
    call("vkGetBufferMemoryRequirements",device,buf,&r);
    call("vkDestroyBuffer",device,buf,nullptr);
    return r.size;
}
static void discard(Buffer &b) {
    if(b.map) call("vkUnmapMemory",device,b.mem);
    call("vkDestroyBuffer",device,b.buf,nullptr);
    call("vkFreeMemory",device,b.mem,nullptr);
    b={};
}
static void populate_slots(ggml_backend_dev_t gpu) {
    const Z reserve=(context_window > 4096 ? 3264ull : 1140ull)<<20;
    constexpr double MiB=1048576.;
    auto available=[&]() -> Z {
        size_t free,total;
        ggml_backend_dev_memory(gpu,&free,&total);
        return free;
    };
    // set_width can grow after allocation, without a reset.
    const U min_slots=(wide_verification ? 64u : 32u)+fixed_slots;
    Z sizes[count], pending=0;
    for(U i=0;i<count;++i) {
        capacities[i]=full_capacity[i];
        pending+=sizes[i]=required(capacities[i]);
    }
    Z free=available();
    const double projected=(double(free)-pending)/MiB;
    U cursor=0,batch=0;
    // WDDM can change the VK_EXT_memory_budget limit as the heap fills.
    // Reserve a provisional slice only for the initial allocation pass.
    size_t unused, heap_size;
    ggml_backend_dev_memory(gpu,&unused,&heap_size);
    Z provisional = (heap_size*12/100);
    // When the heap changes, or before the allocation pass completes, recalc
    // the original cut with actual measurements and roll back surplus cuts.
    const Z initial_capacity = free;
    Z live_bytes = 0;
    auto settle = [&]() {
        Z cap = free + live_bytes;
        U plan[count], next = 0;
        Z need = 0;
        for(U i=0;i<count;++i) {
            plan[i] = full_capacity[i];
            need += required(plan[i]);
        }
        while(next<sizeof(cuts)/sizeof(*cuts) && (next<80 || need+reserve>cap)) {
            auto i=cuts[next++];
            if(plan[i]<=min_slots) continue;
            need-=required(plan[i]);
            plan[i]-=8;
            need+=required(plan[i]);
        }
        std::fprintf(stderr,"[settle] proposed=%u actual=%u budget_delta=%+.2f MiB\n",
                     cursor,next,(double(cap)-initial_capacity)/MiB);
        provisional=0;
        if(next>=cursor) return;
        cursor=next;
        pending=0;
        for(U i=0;i<count;++i) {
            auto &b=banks[i];
            if(b.slots.buf && capacities[i]!=plan[i]) discard(b.slots);
            sizes[i]=required(capacities[i]=plan[i]);
            if(!b.slots.buf) pending+=sizes[i];
        }
        free=available();
    };

    std::fprintf(stderr,"[cache] start free %.2f full %.2f projected %.2f MiB\n",
                 free/MiB,pending/MiB,projected);
    for(;;) {
        // Reclaim changed banks before any replacement allocation. No command
        // or descriptor refers to the slots until initialization returns.
        U before=cursor;
        Z reclaimed=0;
        while((cursor<80 || pending+reserve+provisional>free+reclaimed) && cursor<sizeof(cuts)/sizeof(*cuts)) {
            U i=cuts[cursor++];
            if (capacities[i] <= min_slots) continue;
            if(banks[i].slots.buf) {
                discard(banks[i].slots);
                reclaimed+=sizes[i];
            } else pending-=sizes[i];
            capacities[i]-=8;
            pending+=sizes[i]=required(capacities[i]);
        }
        if(reclaimed) free=available();
        if(cursor!=before)
            std::fprintf(stderr,"[cache] cut +%u total %u released %.2f free %.2f pending %.2f MiB\n",
                         8*(cursor-before),8*cursor,reclaimed/MiB,free/MiB,pending/MiB);
        if(reclaimed) { live_bytes-=reclaimed; continue; } // re-evaluate even when the previous reading was clamped
        if (provisional && !pending) { settle(); continue; }
        if(!pending) break;
        Z written=0;
        U filled=0;
        // A cut discards an entire seeded bank. Defer the next victims.
        // Re-read cursor after budget changes, including predict's rollback.
        U order[count], first=count;
        bool seen[count]={};
        auto defer_bank=[&](U i) {
            if(seen[i]) return;
            seen[i]=true;
            order[--first]=i;
        };
        constexpr U end=sizeof(cuts)/sizeof(*cuts);
        U ahead=cursor, behind=provisional ? cursor : 0;
        // Cuts may recur, but predict can undo cuts only at its first settlement.
        // Rank two upcoming cuts per previous cut until the budget settles.
        while(first && (ahead<end || behind)) {
            if(ahead<end) defer_bank(cuts[ahead++]);
            if(ahead<end) defer_bank(cuts[ahead++]);
            if(behind) defer_bank(cuts[--behind]);
        }
        // Include untouched banks even if the cut list is exhausted.
        for(U i=0;i<count;++i) if(!seen[i]) order[--first]=i;
        for(U i:order) {
            auto &b=banks[i];
            if(b.slots.buf) continue;
            b.slots=buffer(3*capacities[i]*stride,32,7);
            // Same three contiguous views as Mirror::init, including on reseed.
            for(U side=0;side<3;++side)
                seed(i,side,static_cast<const char *>(b.mapped)+side*bytes);
            written+=sizes[i];
            pending-=sizes[i];
            if(++filled==2) break;
        }
        _mm_sfence();
        double expected=(double(free)-written)/MiB;
        free=available();
        live_bytes+=written;
        std::fprintf(stderr,"[cache] batch %u alloc %.2f expected %.2f actual %.2f delta %+.2f pending %.2f projected %.2f MiB cut %u\n",
                     ++batch,written/MiB,expected,free/MiB,free/MiB-expected,pending/MiB,
                     (double(free)-pending)/MiB,8*cursor);
        if(provisional && free+live_bytes+(128ull<<20)<initial_capacity)
            settle();
    }
    std::fprintf(stderr,"[cache] final free %.2f MiB cut %u banks",free/MiB,8*cursor);
    for(U c:capacities) std::fprintf(stderr," %u",c);
    std::fprintf(stderr,"\n");
}
static bool init(ggml_backend_dev_t gpu) {
    if(!device || !(native_dsl=dsl[device])) return false;
    for(auto &b:banks) if(!b.source || !b.mapped) return false;
    Binding bs[4];
    for(U j=0;j<4;j++) bs[j]={j,7,1,32};
    desc=make("vkCreateDescriptorSetLayout",SetLayout{{32},0,4,bs});
    layout=make("vkCreatePipelineLayout",Layout{{30},0,1,&desc});
    U sizes[]={7,256*count};
    pool=make("vkCreateDescriptorPool",Pool{{33},0,24*count,1,sizes});
    inline_q8::init();
    choose=kernel(route);
    choose_wide=kernel(wide);
    choose_one=kernel(single); many8p=kernel(many8); many256p=kernel(many256);
    gather=kernel(fill);
    gather_down=kernel(fill_down); stream=kernel(stream_down); part[0]=kernel(part0); part[1]=kernel(part1);
    create_metadata();
    for(auto &b:banks) {
        if (wide_verification) {
            b.transfer8=new_set(desc);
            for(auto &set:b.native8) set=new_set(native_dsl);
        }
        if (std::getenv("ZEN_PIN_PAIR")) {
            b.transfer2=new_set(desc);
            for(auto &set:b.native2) set=new_set(native_dsl);
        }
        b.transfer=new_set(desc); b.checkpoint_load=new_set(desc);
        for(auto &set:b.load) set=new_set(native_dsl);
        for(auto &set:b.bulk) set=new_set(native_dsl);
        for(auto &set:b.native) set=new_set(native_dsl);
    }
    U range[]={32,0,124};
    hot::native=make("vkCreatePipelineLayout",Layout{{30},0,1,&native_dsl,1,range});
    hot::store=kernel(pi_store,hot::native);
    load_bulk=kernel(compose,hot::native);
    populate_slots(gpu);
    loan=U(std::max_element(capacities,capacities+count)-capacities);
    if(capacities[loan]*3>=256) staged=banks[loan].slots;
    U total_slots=0;
    for(U c:capacities) total_slots+=c;
    reset_cache(true);
    lead::init();
    std::fprintf(stderr,"[cache] %u layers, %u total slots, %.2f MiB local, %.2f MiB host\n",
                 count,total_slots,3.*total_slots*stride/1048576.,3.*count*bytes/1048576.);
    return true;
}
static void report() {
    Z steps=0,misses=0,routed=0;
    for(auto &b:banks) {
        auto p=static_cast<const volatile U *>(b.meta.map);
        routed+=p[37]; steps+=p[32]; misses+=p[33];
    }
    std::fprintf(stderr,"[cache] %llu misses / %llu routed, %.3f MiB host reads/round\n",
                 misses,routed,steps ? 3.*stride*misses*count/(1048576.*steps) : 0.);
}
static void release_all() {
    if(!pool) return;
    lead::close();
    std::fprintf(stderr,"[checkpoint] banks=%u sides=%u\n",tail_banks,tail_sides);
    for(H p:{choose,choose_wide,choose_one, many8p, many256p,gather,gather_down,stream,part[0],part[1],load_bulk}) call("vkDestroyPipeline",device,p,nullptr);
    inline_q8::close();
    hot::buffers.clear();
    call("vkDestroyPipeline",device,hot::store,nullptr);
    call("vkDestroyPipelineLayout",device,hot::native,nullptr);
    call("vkDestroyDescriptorPool",device,pool,nullptr);
    call("vkDestroyPipelineLayout",device,layout,nullptr);
    call("vkDestroyDescriptorSetLayout",device,desc,nullptr);
    release_metadata();
    for(auto &b:banks) {
        discard(b.slots);
    }
    staged={};
    std::fprintf(stderr,"[fjord] bulks=%llu restores=%llu\n",draft_bulks,draft_restores);
    draft_copy.reset();
    draft_pages={};
    saved.clear(); pool=nullptr;
}
#undef HOT_CHECK
}
