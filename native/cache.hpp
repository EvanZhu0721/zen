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
static Buffer buffer(Z size,U usage,U flags) {
    Buffer b{};
    b.buf=make("vkCreateBuffer",BufferInfo{{12},0,size,usage});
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
    H bulk[3]{}, load[3]{};
    H source{}, memory{}, transfer{}, native[3]{};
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
    U four, params, sets, ranges, alias, candidates, hits[4], gates, missed, partial;
};
static thread_local Counts count;

// The backend can reuse descriptor writes from the warm pass. Remember only
// the scan and the three possible destination sizes of its four store nodes.
static void remember(const Write &w) {
    buffers.erase(w.set);
    if (w.type!=7 || !w.buffers) return;
    auto r=w.buffers;
    if (w.count!=11 && (w.count!=2 || (r[1].size!=32768 && r[1].size!=65536 && r[1].size!=512))) return;
    std::copy_n(r,w.count,buffers[w.set].begin());
}

static bool layout_matches(const Ranges &r) {
    ++count.sets;
    if (r[1].size!=57344 || r[2].size!=114688 || r[3].size!=512 || r[4].size!=512 ||
        r[7].size!=32768 || r[8].size!=65536 || r[9].size!=1024) return false;
    ++count.ranges;
    if (r[5].buffer!=r[6].buffer || r[5].offset!=r[6].offset+65536) return false;
    ++count.alias;
    return true;
}

static void push(U off,U size,const void *data) {
    bound=nullptr;
    delta=candidate=false;
    if (off || !recording || !active || !paired || verify_width!=4) return;
    U p[31];
    if (size==sizeof p) {
        std::memcpy(p,data,sizeof p);
        if (p[0]==32 && p[1]==4 && p[2]==1) ++count.four;
        delta=p[0]==32 && p[1]==4 && p[2]==1 && p[3]==16384 && p[7]==128 &&
              p[8]==4096 && p[10]==128 && p[11]==8192 && p[13]==1 && p[14]==32 &&
              p[16]==16 && p[19]==1 && p[20]==4 && p[21]==1 &&
              p[22]==128 && p[23]==2048 && p[25]==128 && p[26]==4096 &&
              p[28]==1 && p[29]==32;
        if (delta) ++count.params;
    } else if (size==120 && scan) {
        std::memcpy(p,data,size);
        // K/V are [128, heads, 4, 1]. The two scalar streams each
        // target a flat 128-float view of the pending gate/beta storage.
        candidate=p[9]==128 && ((p[0]==8192 && p[10]==16 && p[11]==4) ||
                  (p[0]==16384 && p[10]==32 && p[11]==4) || p[0]==128);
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
        // Its [128,32,4] result looks like a V copy, but Z spans four
        // 12288-float QKVZ rows and writes to scratch, outside the cache.
        if (copy[0].size==163840 && copy[1].size==65536 &&
            copy[1].buffer!=r[7].buffer && copy[1].buffer!=r[8].buffer && copy[1].buffer!=r[9].buffer) {
            ++count.gates;
            return false;
        }
        ++count.candidates;
        for (U side=0;side<4;++side) {
            auto dst=r[side<2 ? 7+side : 9];
            if (side>=2) { dst.size=512; if (side==3) dst.offset+=512; }
            if ((seen&(1u<<side)) || !same(copy[0],r[1+side]) || !same(copy[1],dst)) continue;
            // Use the original scan set after GGML's read->write barrier.
            // Leave the graph and allocation lifetimes of all stores intact.
            if (!seen) {
                issue(dev.vkCmdBindPipeline,cmd,1u,store);
                issue(dev.vkCmdBindDescriptorSets,cmd,1u,native,0u,1u,&scan,0u,nullptr);
                dev.run_dispatch(cmd,97u,1u,1u);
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
    if (!active || !paired || verify_width!=4) return;
    if (scan && seen) ++count.partial;
    std::fprintf(stderr,"[hot] %s %u state stores four=%u params=%u sets=%u ranges=%u alias=%u "
                 "candidates=%u K/V/G/B=%u/%u/%u/%u gates=%u missed=%u partial=%u\n",
                 copied && copied==count.four && !count.partial ? "fused" : "matched",
                 copied,count.four,count.params,count.sets,count.ranges,count.alias,count.candidates,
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
    if (!rc && target>=0 && off==0 && mem==banks[target].memory) banks[target].mapped=*ptr;
    return rc;
}
static int bind_memory(H d,H buf,H mem,Z offset) {
    auto ctx=dispatch(d);
    auto bind=reinterpret_cast<decltype(&bind_memory)>(ctx->lookup(d,"vkBindBufferMemory"));
    int rc=bind(d,buf,mem,offset);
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
    reinterpret_cast<decltype(&push)>(ctx->vkCmdPushConstants)(cmd,l,stages,off,size,data);
    hot::push(off,size,data);
    pushed=cmd;
    eligible=false;
    if(!active || off || size!=48) return;
    U p[12];
    std::memcpy(p,data,sizeof p);
    eligible=(p[0]==2048 || p[0]==512) && p[1]==p[0] && p[2]==p[0] &&
             p[3]*p[0]==1048576 && p[4]==1048576 && (p[7]==0 || p[7]==4) &&
             p[8]==8 && (p[9]==1 || p[9]==8) && (paired ? p[10]<verify_width && (p[11]==8 || p[11]==256) : !p[10]);
    row_stride=paired ? p[11] : 0;
    if (eligible && recording && paired && verify_width==4 && verify_limit==4 &&
        stages==32 && !p[10] && p[5]==p[0]*p[9] && p[6]==8*p[3])
        drive::cols=p[0];
}
static void bind_pipeline(H cmd,U point,H p) {
    if (drive::drop) return;
    auto ctx=dispatch(cmd);
    if(point==1)p=causal::choose_pipeline(cmd,p);
    reinterpret_cast<decltype(&bind_pipeline)>(ctx->vkCmdBindPipeline)(cmd,point,p);
    if((active || pi_bulk) && point==1) pipeline=p;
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
                bool borrowing = b.slots.buf==staged.buf;
                auto prepare = [&](U side,Z at,U grid) {
                    Range in[]={{b.source,side*bytes,bytes},{b.slots.buf,side*stride*cap,stride*cap},
                                {b.meta.buf,0,13312},{staged.buf,at,bytes},s.r[4]};
                    if(borrowing) in[1]=in[0];
                    H copy=b.load[side];
                    write_set(copy,5,in);
                    bind(cmd,1,hot::native,0,1,&copy,0,nullptr);
                    issue(dev.vkCmdBindPipeline,cmd,1u,load_bulk);
                    dev.run_dispatch(cmd,grid,borrowing?257u:256u,1u);
                };
                sync(cmd,2048,2048,96,96);
                if (!pair || first_part) {
                    prepare(s.side,0,7);
                    sync(cmd,2048,2048,96,96);
                }
                if (pair && s.side<2) {
                    if(first_part) prepare(1-s.side,bytes,1);
                    else prepare(2,0,1);
                }
                issue(dev.vkCmdBindPipeline,cmd,1u,pipeline);
                s.r[0]={staged.buf,(pair&&second_part)?bytes:0,bytes};
                write_set(b.bulk[s.side],s.size,s.r);
                return bind(cmd,point,l,0,1,&b.bulk[s.side],0,nullptr);
            }
        }
    }
    if(!active || !eligible || cmd!=pushed || point!=1 || n!=1 || first || dyn ||
       !pipeline || ctx->device!=device) return bind(cmd,point,l,first,n,values,dyn,offsets);
    auto it=saved.find(values[0]);
    if(it==saved.end() || it->second.size!=6) return bind(cmd,point,l,first,n,values,dyn,offsets);
    auto s=it->second;
    auto &b=*s.bank;
    U capacity=capacities[&b-banks];
    if(b.recorded&(1u<<s.side)) return bind(cmd,point,l,0,1,&b.native[s.side],0,nullptr);
    if(!b.recorded) {
        Range inputs[]={{b.source,0,3*bytes},{b.slots.buf,0,3*capacity*stride},{b.meta.buf,0,13312},s.r[5]};
        write_set(b.transfer,4,inputs);
        bind(cmd,1,layout,0,1,&b.transfer,0,nullptr);
        issue(dev.vkCmdBindPipeline,cmd,1u,!row_stride ? choose_one : verify_width>2 ? (row_stride==8 ? many8p : many256p) : row_stride==8 ? choose : choose_wide);
        dev.run_dispatch(cmd,1u,1u,1u);
        sync(cmd,2048,2050,64,97);
        if(paired && verify_width==4 && s.side<2) {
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
    } else if(paired && verify_width==4 && s.side<2 && b.recorded<4) {
        sync(cmd,2048,2048,64,32);
        bind(cmd,1,layout,0,1,&b.transfer,0,nullptr);
        issue(dev.vkCmdBindPipeline,cmd,1u,stream);
        dev.run_dispatch(cmd,42u,1u,1u);
        issue(dev.vkCmdBindPipeline,cmd,1u,pipeline);
    }
    if(s.side==2) sync(cmd,2048,2048,64,32);
    b.recorded|=1u<<s.side;
    s.r[0]={b.slots.buf,s.side*capacity*stride,capacity*stride};
    s.r[5]={b.meta.buf,3072,4ull*((verify_width-1)*row_stride+8)};
    write_set(b.native[s.side],6,s.r);
    bind(cmd,1,l,0,1,&b.native[s.side],0,nullptr);
}
static void begin_step(bool one, bool pair) {
    hot::scan=nullptr; hot::copied=0;
    drive::batch=nullptr;
    drive::drop=false;
    drive::up=drive::down=drive::cols=0;
    paired=pair;
    active=one;
    for(auto &b:banks) b.recorded=0;
    eligible=false;
    pushed=pipeline=nullptr;
}
static void end_recording() {
    if (active && paired && verify_width==4)
        std::fprintf(stderr,"[drive] gate+up=%u down=%u saved=%u\n",
                     drive::up,drive::down,3*(drive::up+drive::down));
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
    for(U i=0;i<count;++i) {
        auto &b=banks[i];
        U capacity=capacities[i];
        auto p=static_cast<U *>(b.meta.map);
        if(!initial) {
            U owners[184];
            std::memcpy(owners,p+321,capacity*sizeof(U));
            for(U j=0;j<capacity;++j) if(owners[j]!=prior[i][capacity-1-j]+1u)
                for(U s=0;s<3;++s)
                    std::memcpy(static_cast<char *>(b.slots.map)+(s*capacity+j)*stride,
                                b.host[s]+prior[i][capacity-1-j]*stride,stride);
        }
        std::memset(p,0,13312);
        p[35]=capacity;
        U demand = 8*verify_limit;
        p[36]=1+std::min(fixed_slots, capacity-demand);
        // Only the full-width shader consumes this. Pairs use their own kernel.
        p[38]=verify_limit;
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
    constexpr Z reserve=2240ull<<20;
    constexpr double MiB=1048576.;
    auto available=[&]() -> Z {
        size_t free,total;
        ggml_backend_dev_memory(gpu,&free,&total);
        return free;
    };
    // Seed banks with expensive first cuts first, minimizing repeat uploads.
    U order[count], n=0;
    bool seen[count]={};
    for(U i:cuts) if(!seen[i]) {
        seen[i]=true;
        order[count-1-n++]=i;
    }
    Z sizes[count], pending=0;
    for(U i=0;i<count;++i) {
        capacities[i]=full_capacity[i];
        pending+=sizes[i]=required(capacities[i]);
    }
    Z free=available();
    const double projected=(double(free)-pending)/MiB;
    U cursor=0,batch=0;
    std::fprintf(stderr,"[cache] start free %.2f full %.2f projected %.2f MiB\n",
                 free/MiB,pending/MiB,projected);
    for(;;) {
        // Reclaim changed banks before any replacement allocation. No command
        // or descriptor refers to the slots until initialization returns.
        U before=cursor;
        Z reclaimed=0;
        while((cursor<181 || pending+reserve>free+reclaimed) && cursor<sizeof(cuts)/sizeof(*cuts)) {
            U i=cuts[cursor++];
            if (capacities[i] <= 32u) continue;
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
        if(reclaimed) continue; // re-evaluate even when the previous reading was clamped
        if(!pending) break;
        Z written=0;
        U filled=0;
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
        std::fprintf(stderr,"[cache] batch %u alloc %.2f expected %.2f actual %.2f delta %+.2f pending %.2f projected %.2f MiB cut %u\n",
                     ++batch,written/MiB,expected,free/MiB,free/MiB-expected,pending/MiB,
                     (double(free)-pending)/MiB,8*cursor);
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
    U sizes[]={7,121*count};
    pool=make("vkCreateDescriptorPool",Pool{{33},0,10*count,1,sizes});
    choose=kernel(route);
    choose_wide=kernel(wide);
    choose_one=kernel(single); many8p=kernel(many8); many256p=kernel(many256);
    gather=kernel(fill);
    gather_down=kernel(fill_down); stream=kernel(stream_down); part[0]=kernel(part0); part[1]=kernel(part1);
    for(auto &b:banks) {
        b.meta=buffer(13312,32|256,7);
        b.transfer=new_set(desc);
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
    for(H p:{choose,choose_wide,choose_one, many8p, many256p,gather,gather_down,stream,part[0],part[1],load_bulk}) call("vkDestroyPipeline",device,p,nullptr);
    hot::buffers.clear();
    call("vkDestroyPipeline",device,hot::store,nullptr);
    call("vkDestroyPipelineLayout",device,hot::native,nullptr);
    call("vkDestroyDescriptorPool",device,pool,nullptr);
    call("vkDestroyPipelineLayout",device,layout,nullptr);
    call("vkDestroyDescriptorSetLayout",device,desc,nullptr);
    for(auto &b:banks) {
        discard(b.meta);
        discard(b.slots);
    }
    staged={};
    saved.clear(); pool=nullptr;
}
#undef HOT_CHECK
}
