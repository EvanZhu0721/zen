// Inside cache, at the Vulkan module/pipeline boundary.
namespace causal {
using Words=std::vector<U>;
static std::mutex lock;
static std::unordered_map<H,Words> modules;
struct Variant { H alt; U tiles; H folded_layout; };
static thread_local H folded_cmd,folded_layout;
static std::unordered_map<H,Variant> pipelines;
static thread_local U folded_tiles;


static Words rewrite(const Words &w) {
    U next=w[3], ui=0,fp=0,hf=0,bt=0,b4=0,wg=0,wgt=0,pc=0,pui=0,mask=0,ph=0;
    std::vector<U> binding(next,~0u),vec(next),ptr(next),base(next),index(next);
    auto fresh=[&](){return next++;};
    for(size_t i=5;i<w.size();i+=w[i]>>16){
        auto a=&w[i];
        switch(a[0]&65535){
        case 71:
            if(a[2]==33) binding[a[1]]=a[3];
            if(a[2]==11 && a[3]==26) wg=a[1];
            break;
        case 20: bt=a[1]; break;
        case 21: if(a[2]==32 && !a[3]) ui=a[1]; break;
        case 22: if(a[2]==32) fp=a[1]; if(a[2]==16) hf=a[1]; break;
        case 23: if(a[3]==4){vec[a[1]]=a[2]; if(a[2]==bt)b4=a[1];} break;
        case 32: ptr[a[1]]=a[3]; if(a[2]==9 && a[3]==ui)pui=a[1]; break;
        case 59:
            if(a[2]==wg)wgt=ptr[a[1]];
            if(a[3]==9)pc=a[2];
            break;
        case 65: case 66:
            if((a[0]>>16)==6){
                base[a[2]]=binding[a[3]]; index[a[2]]=a[5];
                if(base[a[2]]==3 && ptr[a[1]]==hf){mask=a[3];ph=a[1];}
            }
            break;

        }
    }
    if(!ui||!fp||!hf||!bt||!wgt||!pc||!pui||!mask||!ph)return {};
    Words out(w.begin(),w.begin()+5);
    auto emit=[&](U op,std::initializer_list<U> args){
        out.push_back(U(args.size()+1)<<16|op);
        out.insert(out.end(),args);
    };
    U zero=fresh(),one=fresh(),kn=fresh(),stride=fresh(),fz=fresh();
    bool decl=false;
    std::unordered_map<U,U> zeros;
    U sites=0;
    for(size_t i=5;i<w.size();i+=w[i]>>16){
        auto a=&w[i]; U op=a[0]&65535,n=a[0]>>16;
        if(op==54&&!decl){
            decl=true;
            if(!b4){b4=fresh();emit(23,{b4,bt,4});}
            emit(43,{ui,zero,0}); emit(43,{ui,one,1}); emit(43,{ui,kn,31});
            emit(43,{ui,stride,128}); emit(43,{fp,fz,0});
            for(U t=1;t<w[3];++t)if(vec[t]==hf){
                zeros[t]=fresh();emit(46,{t,zeros[t]});
            }
        }
        if(op!=61||base[a[3]]!=2||vec[a[1]]!=hf){
            out.insert(out.end(),a,a+n);continue;
        }
        ++sites;
        U raw=fresh();
        out.insert(out.end(),a,a+n);out[out.size()-n+2]=raw;
        auto binary=[&](U code,U t,U x,U y){
            U v=fresh();emit(code,{t,v,x,y});return v;
        };
        auto pushval=[&](U field){
            U p=fresh(),v=fresh();emit(65,{pui,p,pc,field});emit(61,{ui,v,p});return v;
        };
        U g=fresh(),x=fresh();emit(61,{wgt,g,wg});emit(81,{ui,x,g,0});
        U k=pushval(kn),den=fresh();
        U split=binary(172,bt,k,one);
        emit(169,{ui,den,split,k,one});
        U row=binary(134,ui,x,den);
        U slot=binary(134,ui,index[a[3]],stride);
        U pos=binary(128,ui,binary(132,ui,row,pushval(one)),slot);
        U mp=fresh(),m=fresh(),f=fresh();
        emit(65,{ph,mp,mask,zero,pos});emit(61,{hf,m,mp});emit(115,{fp,f,m});
        U live=binary(180,bt,f,fz),cond=fresh();
        emit(80,{b4,cond,live,live,live,live});
        emit(169,{a[1],a[2],cond,raw,zeros.at(a[1])});
    }
    out[3]=next;
    return sites?out:Words{};
}

}

#include "expert.hpp"

namespace drive {
using Words=causal::Words;
static std::unordered_map<H,Words> modules;
static std::unordered_map<H,H> pipelines;

// GGML's Q6_K shader uses z only for rows above maxComputeWorkGroupCount.x.
// Neither 512 nor 2048 needs that split. In the new pipeline, keep the row
// expression at z=0 and read the token number from WorkGroupID.z instead.
// Preserve the native SPIR-V arithmetic, specialization and subgroup size.
static Words rewrite(const U *w,size_t size) {
    U group=0,pc=0,ui=0,zero=0;
    bool q6=false,ids=false;
    for (size_t i=5;i<size;i+=w[i]>>16) {
        auto a=w+i;
        if ((a[0]&65535)==54) break;
        if ((a[0]&65535)!=71 || a[0]>>16!=4) continue;
        if (a[2]==11 && a[3]==26) group=a[1];
        if (a[2]==6 && a[3]==210) q6=true;
        if (a[2]==33 && a[3]==5) ids=true;
    }
    if (!group || !q6 || !ids) return {};
    Words code(w,w+size),value(w[3],~0u);
    const U *axis=nullptr;
    U rows=0,tokens=0;
    for (size_t i=5;i<size;i+=w[i]>>16) {
        auto a=w+i;
        U op=a[0]&65535,n=a[0]>>16;
        if (op==21 && a[2]==32 && !a[3]) ui=a[1];
        if (op==43 && n==4) {
            value[a[2]]=a[3];
            if (a[1]==ui && !a[3]) zero=a[2];
        }
        if (op==59 && a[3]==9) pc=a[2];
        if (op==65 && n==5) {
            if (a[3]==group && value[a[4]]==2) axis=a;
            if (pc && a[3]==pc && value[a[4]]==10) {
                if (!axis || !rows) return {};
                // OpAccessChain, same result ID, input pointer in place of PC.
                code[i+1]=axis[1]; code[i+3]=group; code[i+4]=axis[4];
                ++tokens;
            }
        }
        if (op==61 && axis && a[3]==axis[2]) {
            if (n!=4 || a[1]!=ui || !zero) return {};
            code[i]=(4u<<16)|83; // OpCopyObject uint zero
            code[i+3]=zero;
            ++rows;
        }
    }
    return rows==1 && (tokens==2 || tokens==3) ? std::move(code) : Words{};
}

static void prepare(H handle,const Module &m) {
    auto code=rewrite(m.code,m.size/4);
    std::lock_guard<std::mutex> guard(causal::lock);
    if(inline_q8::match(m)) inline_q8::modules[handle]=true;
    else inline_q8::modules.erase(handle);
    if (code.empty()) modules.erase(handle);
    else modules[handle]=std::move(code);
}

static void create(H d,H c,const Compute &info,H cb,H native) {
    Words code;
    {
        std::lock_guard<std::mutex> guard(causal::lock);
        auto it=modules.find(info.stage.module);
        if (it==modules.end()) return;
        code=std::move(it->second);
        modules.erase(it);
    }
    auto get=dispatch(d)->lookup;
    auto alt=info;
    Module m={{16},0,code.size()*4,code.data()};
    auto shader=reinterpret_cast<int(*)(H,const Module*,H,H*)>(get(d,"vkCreateShaderModule"));
    if (shader(d,&m,nullptr,&alt.stage.module)) return;
    H p{};
    auto fn=reinterpret_cast<int(*)(H,H,U,const Compute*,H,H*)>(get(d,"vkCreateComputePipelines"));
    int rc=fn(d,c,1,&alt,cb,&p);
    reinterpret_cast<void(*)(H,H,H)>(get(d,"vkDestroyShaderModule"))(d,alt.stage.module,nullptr);
    if (!rc) {
        std::lock_guard<std::mutex> guard(causal::lock);
        pipelines[native]=p;
    }
}

static thread_local H batch;
static thread_local U expected,cols,up,down,saved;
static thread_local bool drop;

// ggml_vk_mul_mat_vec_id_q_f16 loops over tokens with the same six ranges.
// Only the tenth (zero-based) push word changes. Omit the remaining redundant
// push/bind/set/dispatch sequences from the recorded command buffer.
static bool skip(H cmd,U stages,U off,U size,const void *data) {
    cols=0;
    drop=false;
    if (!batch) return false;
    U p[12];
    if (cmd==batch && stages==32 && !off && size==sizeof p) {
        std::memcpy(p,data,sizeof p);
        if (p[10]==expected) {
            if (++expected==U(verify_width)) batch=nullptr;
            return drop=true;
        }
    }
    batch=nullptr;
    return false;
}

static bool run(H cmd,U x,U y,U z) {
    if (drop) { drop=false; ++saved; return true; }
    if (inline_q8::use_glu && cmd==pushed) {
        inline_q8::use_glu=false;
        issue(dev.vkCmdBindPipeline,cmd,1u,inline_q8::glu_op);
        dev.run_dispatch(cmd,64u*(paired ? U(verify_width) : 1u),1u,1u);
        issue(dev.vkCmdBindPipeline,cmd,1u,pipeline);
        ++inline_q8::glu_hits;
        return true;
    }
    if (inline_q8::pending) {
        H op=inline_q8::pending;
        inline_q8::pending=nullptr;
        if(cmd==pushed && y==8 && z==1) {
            // Each token has independent activations and routed IDs. Both
            // 2-, 4- and 8-row calls already bind the full contiguous ranges.
            U tokens=paired && !inline_q8::pc[10] && (verify_width==2 || verify_width==4 || verify_width==8)
                     ? U(verify_width) : 1u;
            issue(dev.vkCmdBindPipeline,cmd,1u,op);
            dev.run_dispatch(cmd,op==inline_q8::down_op ? 256u : 32u,y,tokens);
            if(tokens>1) {
                expected=1;
                batch=cmd;
                ++(op==inline_q8::down_op ? down : up);
            }
            cols=0;
            inline_q8::hits+=tokens;
            inline_q8::expands=op==inline_q8::down_op ? 0u : inline_q8::expands+tokens;
            return true;
        }
    }
    if (!cols || cmd!=pushed || y!=8 || z!=1) return false;
    auto k=cols;
    cols=0;
    H alt;
    {
        std::lock_guard<std::mutex> guard(causal::lock);
        auto it=pipelines.find(pipeline);
        if (it==pipelines.end()) return false;
        alt=it->second;
    }
    issue(dev.vkCmdBindPipeline,cmd,1u,alt);
    dev.run_dispatch(cmd,x,y,U(verify_width));
    expected=1;
    batch=cmd;
    ++(k==2048 ? up : down);
    return true;
}
}

namespace causal {
static int module(H d,const Module *info,H cb,H *out){
    auto fn=reinterpret_cast<decltype(&module)>(dispatch(d)->lookup(d,"vkCreateShaderModule"));
    int rc=fn(d,info,cb,out);
    if(rc)return rc;
    drive::prepare(*out,*info);
    auto w=info->code;
    for(size_t i=5;i<info->size/4;i+=w[i]>>16){
        if((w[i]&65535)==54)break;
        if((w[i]&65535)==71 && w[i+2]==1 && w[i+3]==17){
            std::lock_guard<std::mutex> guard(lock);
            modules[*out]=Words(w,w+info->size/4);break;
        }
    }
    return rc;
}
struct Spec {U count; H entries; Z bytes; const U *values;};
static int create(H d,H c,U n,const Compute *info,H cb,H *out){
    auto get=dispatch(d)->lookup;
    auto fn=reinterpret_cast<decltype(&create)>(get(d,"vkCreateComputePipelines"));
    int rc=fn(d,c,n,info,cb,out);
    if(!rc) {
        std::lock_guard<std::mutex> guard(lock);
        for(U j=0;j<n;++j) if(inline_q8::modules.count(info[j].stage.module))
            inline_q8::pipes[out[j]]=true;
    }
    if(rc||n!=1||!info->stage.spec)return rc;
    auto spec=*static_cast<const Spec*>(info->stage.spec);
    if (spec.count==2 && spec.bytes==8) drive::create(d,c,*info,cb,*out);
    auto s=spec.values;
    if(spec.count!=18||spec.bytes!=72||s[12]!=1||s[13]!=1||s[3]!=256||s[4]!=256||!s[17]||
       !(s[10]&2)||(s[10]&(16|64|512))||s[16])return rc;
    std::lock_guard<std::mutex> guard(lock);
    auto it=modules.find(info->stage.module);
    if(it==modules.end())return rc;
    auto code=rewrite(it->second);
    if(code.empty())return rc;
    auto alt=*info;
    Module m={{16},0,code.size()*4,code.data()};
    check(reinterpret_cast<decltype(&module)>(get(d,"vkCreateShaderModule"))(d,&m,nullptr,&alt.stage.module),"masked module");
    Words vals(s,s+18);
    vals[17]=1;
    vals[5]=1; // stage direct cooperative loads through checked vec4 loads
    spec.values=vals.data();alt.stage.spec=&spec;
    H p{};
    int result=fn(d,c,1,&alt,cb,&p);
    reinterpret_cast<void(*)(H,H,H)>(get(d,"vkDestroyShaderModule"))(d,alt.stage.module,nullptr);
    check(result,"masked pipeline");
    pipelines[*out]={p,s[17],s[17]>1?alt.layout:nullptr};
    std::fprintf(stderr,"mask Flash Br=%u Bc=%u H=%u flags=%u clamp=%u fold=%u\n",s[1],s[2],s[4],s[10],s[5],s[17]);
    return rc;
}
static H choose_pipeline(H cmd,H p){
    folded_cmd=nullptr;
    if(!paired || (verify_width!=4 && verify_width!=2 && (verify_width!=8 || std::getenv("ZEN_TEST_MASK_OFF"))))return p;
    std::lock_guard<std::mutex> guard(lock);
    auto it=pipelines.find(p);
    if(it==pipelines.end())return p;
    folded_layout=it->second.folded_layout;
    if(folded_layout)folded_cmd=cmd;
    folded_tiles=(verify_width+it->second.tiles-1)/it->second.tiles;return it->second.alt;
}
static U groups(H cmd,U x){
    if(cmd!=folded_cmd)return x;
    folded_cmd=nullptr;
    // One token per workgroup, 16 Q heads / 2 KV heads. Preserve all K splits.
    const U rows=8;
    auto ctx=dispatch(cmd);
    using Push=void(*)(H,H,U,U,U,const void*);
    reinterpret_cast<Push>(ctx->vkCmdPushConstants)(cmd,folded_layout,32,0,4,&rows);
    return verify_width*(x/folded_tiles);
}
static void destroy(H d,H p,H cb){
    auto fn=reinterpret_cast<decltype(&destroy)>(dispatch(d)->lookup(d,"vkDestroyPipeline"));
    std::lock_guard<std::mutex> guard(lock);
    inline_q8::pipes.erase(p);
    auto alt=drive::pipelines.find(p);
    if (alt!=drive::pipelines.end()) { fn(d,alt->second,cb); drive::pipelines.erase(alt); }
    auto it=pipelines.find(p);
    if(it!=pipelines.end()){fn(d,it->second.alt,cb);pipelines.erase(it);}
    fn(d,p,cb);
}
}