// Private explicit layer for the one Vulkan instance in this Q6 trunk.
// Vulkan loader interface v2, Windows x64. Uses only the public ABI fields
// consumed here so that building the backend needs no installed Vulkan SDK.
#pragma once
#include <cstdint>
#include <array>
#include <mutex>
#include <unordered_map>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <memory>
#include <immintrin.h>

#include "placement.hpp"
extern bool pi_bulk, pi_checkpoint_tail;
#include "ggml-cpu.h"
#include "ggml-quants.h"
int fjord_down(const ggml_tensor *);
namespace replay_vk {
static thread_local bool fjord_active;
static thread_local uint32_t fjord_pc[12];
using Handle = void *;
using Proc = void (*)();
using Lookup = Proc (*)(Handle, const char *);
struct Interface {
    int type; void * next; uint32_t version;
    Lookup instance, device, physical;
};
struct Header { int type; const Header * next; };
struct Link { Link * next; Lookup instance, other; };
struct Chain { Header header; int function; Link * link; };
struct BeginInfo { Header header; uint32_t flags; const void * inheritance; };
struct SubmitInfo {
    Header header;
    uint32_t waits; const Handle * wait_list; const uint32_t * stages;
    uint32_t count; const Handle * commands;
    uint32_t signals; const Handle * signal_list;
};
static_assert(sizeof(Interface)==48 && sizeof(Chain)==32 && sizeof(BeginInfo)==32 &&
              sizeof(SubmitInfo)==72, "x64 loader interface expected");
using CreateInstance = int (*)(const Header *, const void *, Handle *);
using CreateDevice = int (*)(Handle, const Header *, const void *, Handle *);
using Begin = int (*)(Handle, const BeginInfo *);
using Submit = int (*)(Handle, uint32_t, const SubmitInfo *, Handle);
struct FenceInfo { Header header; uint32_t flags; };
using CreateFence = int (*)(Handle, const FenceInfo *, const void *, Handle *);
using DestroyFence = void (*)(Handle, Handle, const void *);
using GetFenceStatus = int (*)(Handle, Handle);
using ResetFences = int (*)(Handle, uint32_t, const Handle *);

struct QueueInfo {Header h; uint32_t flags,family,index;};
struct Family {uint32_t flags, count, bits, extent[3];};
struct Dispatch {
    Handle key;
    Handle device;
    Lookup lookup;
    Handle physical;
    Handle compute;
    uint32_t family;
    bool dot;
    QueueInfo extra;
    int (*set_data)(Handle,Handle);
    Begin begin;
    Submit submit;
    Proc vkCmdPushConstants, vkCmdBindPipeline, vkCmdBindDescriptorSets, vkUpdateDescriptorSets, vkCmdPipelineBarrier, vkCmdDispatchIndirect;
    void (*run_dispatch)(Handle,uint32_t,uint32_t,uint32_t);
};
static std::vector<Dispatch> devices;
static Handle instance;
static Lookup next_instance, next_physical;
static Dispatch * dispatch(Handle object) {
    if (!object) return nullptr;
    Handle key;
    std::memcpy(&key, object, sizeof key);
    for (auto & d : devices) if (d.key == key) return &d;
    return nullptr;
}

struct Tape {
    Handle queue = nullptr;
    Submit submit = nullptr;
    std::vector<Handle> commands;
    size_t submitted = 0;
    bool valid = true;
    bool reading = false;
    bool flushed = false;
    Handle device = nullptr, fence = nullptr;
    DestroyFence destroy = nullptr;
    GetFenceStatus status = nullptr;
    ResetFences reset = nullptr;

    bool wait() const {
        timing::Wait fence_timer;
        int rc;
        while ((rc = status(device, fence)) == 1) {
            for (int i=0; i<128; ++i) _mm_pause();
        }
        return rc == 0 && reset(device, 1, &fence) == 0;
    }
    bool finish_reads() {
        auto d = dispatch(queue);
        if (!d || !flushed) return false;
        device = d->device;
        auto create = reinterpret_cast<CreateFence>(d->lookup(device, "vkCreateFence"));
        destroy = reinterpret_cast<DestroyFence>(d->lookup(device, "vkDestroyFence"));
        status = reinterpret_cast<GetFenceStatus>(d->lookup(device, "vkGetFenceStatus"));
        reset = reinterpret_cast<ResetFences>(d->lookup(device, "vkResetFences"));
        const FenceInfo info{{8, nullptr}, 0};
        return create && destroy && status && reset && !create(device, &info, nullptr, &fence)
            && !submit(queue, 0, nullptr, fence) && wait();
    }
    void release() {
        if (fence) destroy(device, fence, nullptr);
        *this = {};
    }

    bool complete() const {
        return valid && submit && submitted && submitted == commands.size();
    }
    bool run() const {
        const SubmitInfo info{{4, nullptr}, 0, nullptr, nullptr,
                              uint32_t(commands.size()), commands.data(), 0, nullptr};
        return submit(queue, 1, &info, fence) == 0 && (!fence || wait());
    }
};
static thread_local Tape * recording;

static int begin(Handle cmd, const BeginInfo * info) {
    auto d = dispatch(cmd);
    if (!d) return -3;
    if (!recording) return d->begin(cmd, info);
    auto reusable = *info;
    reusable.flags &= ~1u; // VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    int rc = d->begin(cmd, &reusable);
    if (rc) recording->valid = false;
    else recording->commands.push_back(cmd);
    return rc;
}

namespace cache { namespace lead {
    static int submit(uint32_t,const SubmitInfo*,Handle);
    static bool intercept(Handle);
} }
#include "batch.hpp"
static int submit(Handle queue, uint32_t count, const SubmitInfo * infos, Handle fence) {
    auto d = dispatch(queue);
    if (!d) return -3;
    if (recording) {
        auto & t = *recording;
        if ((t.queue && queue != t.queue) || !count) t.valid = false;
        t.queue = queue;
        t.submit = d->submit;
        for (uint32_t i=0; i<count && t.valid; ++i) {
            const auto & s = infos[i];
            // This build attaches an empty timeline-semaphore info struct.
            // The last submit can signal our own, capture-only GGML event.
            // Subsequent executions wait on a dedicated host fence instead.
            if (t.flushed || s.waits || s.signals != unsigned(t.reading) || !s.count || (s.header.next &&
                (s.header.next->type != 1000207003 || s.header.next->next))) {
                t.valid = false;
                break;
            }
            t.flushed = t.reading;
            for (uint32_t j=0; j<s.count; ++j) {
                if (t.submitted >= t.commands.size() || s.commands[j] != t.commands[t.submitted]) {
                    t.valid = false;
                    break;
                }
                ++t.submitted;
            }
        }
    }
    if(cache::lead::intercept(queue)) return cache::lead::submit(count,infos,fence);
    if (fjord_active && fjord_batch::open)
        return fjord_batch::send(*d,queue,count,infos,fence);
    return d->submit(queue, count, infos, fence);
}

static Link * take_link(const Header * info, int type) {
    for (auto p = info->next; p; p=p->next) {
        if (p->type != type) continue;
        auto chain = reinterpret_cast<Chain *>(const_cast<Header *>(p));
        if (chain->function != 0 || !chain->link) continue;
        auto link = chain->link;
        chain->link = link->next;
        return link;
    }
    return nullptr;
}

static int create_instance(const Header * info, const void * allocator, Handle * out) {
    auto link = take_link(info, 47);
    if (!link) return -3;
    next_instance = link->instance;
    next_physical = link->other;
    auto create = reinterpret_cast<CreateInstance>(next_instance(nullptr, "vkCreateInstance"));
    int rc = create(info, allocator, out);
    if (!rc) instance = *out;
    return rc;
}


struct QueueRequest { Header h; uint32_t flags,family,count; const float *priorities; };
struct DeviceRequest {
    Header h; uint32_t flags,count; const QueueRequest *queues;
    uint32_t layers; const void *layer_names;
    uint32_t extensions; const void *extension_names,*features;
};
static_assert(sizeof(QueueRequest)==40 && sizeof(DeviceRequest)==72);
struct ExtraQueue {
    QueueInfo info{};
    int (*set_data)(Handle,Handle) = nullptr;
    std::vector<QueueRequest> requests;
    std::vector<float> priorities;
    DeviceRequest request{};

    const Header *reserve(Handle physical,const Header *source) {
        std::memcpy(&request,source,sizeof request);
        auto q=request.queues[0];
        auto query=reinterpret_cast<void(*)(Handle,uint32_t*,Family*)>(
            next_instance(instance,"vkGetPhysicalDeviceQueueFamilyProperties"));
        uint32_t n=0;
        query(physical,&n,nullptr);
        std::vector<Family> props(n);
        query(physical,&n,props.data());
        uint32_t which=0;
        for (;which<n;++which) {
            if ((props[which].flags&7u)==4u && props[which].count) break;
        }
        if(which==n) return source;
        for (uint32_t i=0;i<request.count;++i) if(request.queues[i].family==which) return source;
        for(auto p=source->next;p;p=p->next) if(p->type==48) {
            auto chain=reinterpret_cast<const Chain*>(p);
            if(chain->function==1) std::memcpy(&set_data,&chain->link,sizeof set_data);
        }
        if(!set_data) return source;
        info={{1000145003},0,which,0};
        priorities.assign(1,1.f);
        requests.assign(request.queues,request.queues+request.count);
        requests.push_back({{2},0,which,1,priorities.data()});
        ++request.count;
        request.queues=requests.data();
        return &request.h;
    }
};

static int create_device(Handle physical, const Header * info, const void * allocator, Handle * out) {
    auto link = take_link(info, 48);
    if (!link) return -3;
    auto get = link->other;
    auto create = reinterpret_cast<CreateDevice>(link->instance(instance, "vkCreateDevice"));
    ExtraQueue extra;
    int rc = create(physical, extra.reserve(physical,info), allocator, out);
    if (!rc) {
        Handle key;
        std::memcpy(&key, *out, sizeof key);
        bool dot = false;
        for (auto p=info->next;p;p=p->next)
            if (p->type==1000280000) dot = reinterpret_cast<const FenceInfo *>(p)->flags != 0;
        devices.push_back({key, *out, get, physical, nullptr, 0, dot, extra.info, extra.set_data,
            reinterpret_cast<Begin>(get(*out, "vkBeginCommandBuffer")),
            reinterpret_cast<Submit>(get(*out, "vkQueueSubmit")),
            get(*out,"vkCmdPushConstants"), get(*out,"vkCmdBindPipeline"), get(*out,"vkCmdBindDescriptorSets"), get(*out,"vkUpdateDescriptorSets"), get(*out,"vkCmdPipelineBarrier"), get(*out,"vkCmdDispatchIndirect"),
            reinterpret_cast<decltype(Dispatch::run_dispatch)>(get(*out,"vkCmdDispatch"))});
    }
    return rc;
}


static void remember_queue(Dispatch *d,uint32_t family,Handle queue) {
    if (d->compute) return;
    auto families=reinterpret_cast<void(*)(Handle,uint32_t*,Family*)>(
        next_instance(instance,"vkGetPhysicalDeviceQueueFamilyProperties"));
    uint32_t n=0;
    families(d->physical,&n,nullptr);
    std::vector<Family> props(n);
    families(d->physical,&n,props.data());
    if (props[family].flags & 2) {
        d->family=family;
        d->compute=queue;
    }
}
static void queue2(Handle dev,const QueueInfo *q, Handle *out) {
    auto d=dispatch(dev);
    reinterpret_cast<decltype(&queue2)>(d->lookup(dev,"vkGetDeviceQueue2"))(dev,q,out);
    remember_queue(d,q->family,*out);
}
static void queue1(Handle dev,uint32_t family,uint32_t index,Handle *out) {
    auto d=dispatch(dev);
    reinterpret_cast<decltype(&queue1)>(d->lookup(dev,"vkGetDeviceQueue"))(dev,family,index,out);
    remember_queue(d,family,*out);
}
#include "cache.hpp"
// A rebuilt graph can reuse CPU addresses after Vulkan storage was freed.
static thread_local uint64_t buffer_epoch;
static void destroy_buffer(Handle device, Handle buffer, const void * allocator) {
    if (buffer) ++buffer_epoch;
    auto d = dispatch(device);
    reinterpret_cast<decltype(&destroy_buffer)>(d->lookup(device,"vkDestroyBuffer"))(device,buffer,allocator);
}
static void run_dispatch(Handle cmd,uint32_t x,uint32_t y,uint32_t z) {
    if (fjord_active && cache::fjord::skip(cmd,y,z)) return;
    if (cache::drive::run(cmd,x,y,z)) return;
    if (cache::hot::dispatch_store(cmd)) return;
    dispatch(cmd)->run_dispatch(cmd,cache::causal::groups(cmd,x),y,z);
}
static Proc command(const char * name) {
    if (!std::strcmp(name,"vkCreateShaderModule")) return reinterpret_cast<Proc>(cache::causal::module);
    if (!std::strcmp(name,"vkCreateComputePipelines")) return reinterpret_cast<Proc>(cache::causal::create);
    if (!std::strcmp(name,"vkDestroyPipeline")) return reinterpret_cast<Proc>(cache::causal::destroy);
    if (!std::strcmp(name,"vkCmdDispatch")) return reinterpret_cast<Proc>(run_dispatch);
    if (!std::strcmp(name, "vkDestroyBuffer")) return reinterpret_cast<Proc>(destroy_buffer);
    if (!std::strcmp(name,"vkCreateBuffer")) return reinterpret_cast<Proc>(cache::create_shared);
    if (!std::strcmp(name, "vkAllocateMemory")) return reinterpret_cast<Proc>(cache::allocate);
    if (!std::strcmp(name, "vkMapMemory")) return reinterpret_cast<Proc>(cache::map_memory);
    if (!std::strcmp(name, "vkBindBufferMemory")) return reinterpret_cast<Proc>(cache::bind_memory);
    if (!std::strcmp(name, "vkCreateDescriptorSetLayout")) return reinterpret_cast<Proc>(cache::create_dsl);
    if (!std::strcmp(name, "vkUpdateDescriptorSets")) return reinterpret_cast<Proc>(cache::update);
    if (!std::strcmp(name, "vkCmdBindPipeline")) return reinterpret_cast<Proc>(cache::bind_pipeline);
    if (!std::strcmp(name, "vkCmdBindDescriptorSets")) return reinterpret_cast<Proc>(cache::bind_sets);
    if (!std::strcmp(name, "vkCmdPushConstants")) return reinterpret_cast<Proc>(cache::push);
    if (!std::strcmp(name, "vkGetDeviceQueue")) return reinterpret_cast<Proc>(queue1);
    if (!std::strcmp(name, "vkGetDeviceQueue2")) return reinterpret_cast<Proc>(queue2);
    if (!std::strcmp(name, "vkBeginCommandBuffer")) return reinterpret_cast<Proc>(begin);
    if (!std::strcmp(name, "vkQueueSubmit")) return reinterpret_cast<Proc>(submit);
    return nullptr;
}
static Proc device_proc(Handle device, const char * name) {
    if (!std::strcmp(name, "vkGetDeviceProcAddr")) return reinterpret_cast<Proc>(device_proc);
    if (auto fn = command(name)) return fn;
    auto d = dispatch(device);
    return d ? d->lookup(device, name) : nullptr;
}
static Proc instance_proc(Handle inst, const char * name) {
    if (!std::strcmp(name, "vkGetInstanceProcAddr")) return reinterpret_cast<Proc>(instance_proc);
    if (!std::strcmp(name, "vkGetDeviceProcAddr")) return reinterpret_cast<Proc>(device_proc);
    if (!std::strcmp(name, "vkCreateInstance")) return reinterpret_cast<Proc>(create_instance);
    if (!std::strcmp(name, "vkCreateDevice")) return reinterpret_cast<Proc>(create_device);
    if (auto fn = command(name)) return fn;
    return inst && next_instance ? next_instance(inst, name) : nullptr;
}
static Proc physical_proc(Handle inst, const char * name) {
    return next_physical ? next_physical(inst, name) : nullptr;
}
}

extern "C" __declspec(dllexport) int vkNegotiateLoaderLayerInterfaceVersion(replay_vk::Interface * info) {
    if (!info || info->type != 1 || info->version < 2) return -3;
    info->version = 2;
    info->instance = replay_vk::instance_proc;
    info->device = replay_vk::device_proc;
    info->physical = replay_vk::physical_proc;
    return 0;
}

void *cache_data(int il) { return replay_vk::cache::banks[il].mapped; }
void cache_allocate(int il) { replay_vk::cache::target = il; }
bool cache_init(ggml_backend_dev_t dev) { return replay_vk::cache::init(dev); }
void lead_start(int n) { replay_vk::cache::lead::start(n); }
void lead_finish(bool success) { replay_vk::cache::lead::finish(success); }
void cache_reset() { replay_vk::cache::reset_cache(); }
// Only valid after all prefill commands have completed.

void draft_capture(bool on) {
    using namespace replay_vk::cache;
    if (on) draft_pages={};
    target=on ? draft_target : -1;
}
uint8_t *draft_backup() {
    using namespace replay_vk::cache;
    if (draft_pages.buf && draft_pages.map)
        draft_copy.reset(new uint8_t[2*bytes]);
    std::fprintf(stderr,"[fjord] mapped=%d\n",int(bool(draft_copy)));
    return draft_copy.get();
}
void restore_slots() {
    using namespace replay_vk::cache;
    if (!staged.buf) return;
    if (staged.buf==draft_pages.buf) {
        std::memcpy(draft_pages.map,draft_copy.get(),2*bytes);
        _mm_sfence();
        ++draft_restores;
        return;
    }
    auto & b=banks[loan];
    auto p=static_cast<const U *>(b.meta.map);
    U cap=capacities[loan], owners[184];
    for (U j=1; j<=cap; ++j) owners[p[2880+j]]=p[320+j];
    for (U i=0; i<(cap*3>=512 ? 512u : 256u); ++i) {
        U owner=owners[i%cap];
        if (!owner || owner>256) std::abort();
        std::memcpy(static_cast<char *>(b.slots.map)+i*stride,b.host[i/cap]+(owner-1)*stride,stride);
    }
}
void cache_step(bool one,bool pair) { replay_vk::cache::begin_step(one,pair); }
void fjord_begin() { replay_vk::cache::fjord::begin(); }
void fjord_end(bool ok) { replay_vk::cache::fjord::end(ok); }
void cache_close() { replay_vk::cache::fjord::close(); replay_vk::cache::release_all(); }
extern "C" __declspec(dllexport) void cache_report() { replay_vk::cache::report(); }
