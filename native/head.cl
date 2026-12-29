#define V 248320
#define L 64
// One work item per contiguous 32-element activation block.
__kernel void quantize_x(__global const float *x, __global uint *qx,
                         __global float *dx) {
    int i=get_global_id(0);
    float16 a=vload16(2*i,x), b=vload16(2*i+1,x);
    float16 m=fmax(fabs(a),fabs(b));
    float8 u=fmax(m.lo,m.hi);
    float4 v=fmax(u.lo,u.hi);
    float2 w=fmax(v.lo,v.hi);
    float peak=fmax(w.x,w.y);
    float mul=peak>0.f ? 127.f/peak : 0.f;
    dx[i]=peak*(1.f/127.f);
    vstore4(as_uint4(convert_char16_sat_rte(a*mul)),2*i,qx);
    vstore4(as_uint4(convert_char16_sat_rte(b*mul)),2*i+1,qx);
}

inline uint unpack4(uint q) {
    // A byte selector indexes {+23, +82, -23, -82} as signed integers.
    const uint lut=0xaee95217u;
    return __builtin_amdgcn_perm(lut,lut,q&0x03030303u);
}
#ifndef __has_builtin
#define __has_builtin(x) 0
#endif
inline int dot_unpacked(uint a,uint x,int acc) {

#if __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true,a,true,x,acc,false);
#elif defined(__opencl_c_integer_dot_product_input_4x8bit_packed) || defined(__CL_KHR_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_PACKED)
    return acc+dot_4x8packed_ss_int(a,x);
#else
    int4 t=convert_int4(as_char4(a))*convert_int4(as_char4(x));
    return acc+t.x+t.y+t.z+t.w;
#endif
}
inline int dot4s(uint q,uint x,int acc) {
    return dot_unpacked(unpack4(q),x,acc);
}
inline int2 dual_dot(uint q,uint x,uint y,int2 acc) {
    uint a=unpack4(q);
    return (int2)(dot_unpacked(a,x,acc.x),dot_unpacked(a,y,acc.y));
}
inline float finish_block(float16 v, __global const half *scales, int k) {
    float8 u=v.lo+v.hi;
    return dot(u.lo+u.hi,(float4)1.f)*vload_half(k,scales);
}
inline float part(__global const uint *bits,__global const half *scales,
                  __global const uint *qx,__global const float *dx,int row) {
    int lane=get_local_id(0), k=row*L+lane;
    uint2 q=vload2(k,bits);
    uint8 x=vload8(lane,qx);
    int a=dot4s(q.x,x.s0,0), b=dot4s(q.y,x.s1,0);
    a=dot4s(q.x>>2,x.s2,a); b=dot4s(q.y>>2,x.s3,b);
    a=dot4s(q.x>>4,x.s4,a); b=dot4s(q.y>>4,x.s5,b);
    a=dot4s(q.x>>6,x.s6,a); b=dot4s(q.y>>6,x.s7,b);
    return (float)(a+b)*(dx[lane]*vload_half(k,scales));
}
inline float exact_part(__global const char *codes,__global const half *scales,
                        __global const float *x,int row) {
    int lane=get_local_id(0), k=row*2*L+lane;
    float16 a=convert_float16(vload16(k,codes));
    float16 b=convert_float16(vload16(k+L,codes));
    return finish_block(fma(a,vload16(2*lane,x),b*vload16(2*lane+1,x)),scales,row*L+lane);
}
inline float reduce_sum(float f,__local float *s) {
    int i=get_local_id(0);
    s[i]=f;
    for(int j=32;j;j>>=1){
        barrier(CLK_LOCAL_MEM_FENCE);
        if(i<j) s[i]+=s[i+j];
    }
    return i == 0 ? s[0] : 0.f;
}
__kernel void coarse(__global const uint *bits,__global const half *scales,
                     __global const uint *qx,__global const float *dx,__global float *y) {
    int r=get_group_id(0);
    __local float s[L];
    float z=reduce_sum(part(bits,scales,qx,dx,r),s);
    if(!get_local_id(0)) y[r]=z;
}
__kernel void coarse_pair(__global const uint *bits,__global const half *scales,
                          __global const uint *qx,__global const float *dx,
                          __global float *first,__global float *second) {
    int r=get_group_id(0), i=get_local_id(0), k=r*L+i;
    uint2 q=vload2(k,bits);
    float scale=vload_half(k,scales);
    uint8 x=vload8(i,qx), y=vload8(i+L,qx);
    int2 a=dual_dot(q.x,x.s0,y.s0,(int2)0), b=dual_dot(q.y,x.s1,y.s1,(int2)0);
    a=dual_dot(q.x>>2,x.s2,y.s2,a); b=dual_dot(q.y>>2,x.s3,y.s3,b);
    a=dual_dot(q.x>>4,x.s4,y.s4,a); b=dual_dot(q.y>>4,x.s5,y.s5,b);
    a=dual_dot(q.x>>6,x.s6,y.s6,a); b=dual_dot(q.y>>6,x.s7,y.s7,b);
    __local float2 s[L];
    s[i]=convert_float2(a+b)*((float2)(dx[i],dx[i+L])*scale);
    for(int j=32;j;j>>=1){
        barrier(CLK_LOCAL_MEM_FENCE);
        if(i<j) s[i]+=s[i+j];
    }
    if(!i){
        first[r]=s[0].x;
        second[r]=s[0].y;
    }
}
__kernel void maxima(__global const float *y,__global float *m,__global uint *ids,
                     __global const float *y2,__global float *m2,__global uint *ids2) {
    // Dimension 1 is zero for single projections. Each group owns one column.
    if(get_group_id(1)){ y=y2; m=m2; ids=ids2; }
    if(get_global_id(0)==0) ids[0]=0;
    __local float s[256];
    int i=get_local_id(0);
    s[i]=y[get_global_id(0)];
    for(int j=128;j;j>>=1){
        barrier(CLK_LOCAL_MEM_FENCE);
        if(i<j) s[i]=fmax(s[i],s[i+j]);
    }
    if(!i) m[get_group_id(0)]=s[0];
}
inline int better(float x,uint r,float y,uint t) {
    return x>y || (x==y && r<t);
}

inline void argmax256(float v,uint r,__local float *val,__local uint *ix,
                      __global uint *out) {
    int i=get_local_id(0);
    val[i]=v;
    ix[i]=r;
    for(int j=128;j;j>>=1){
        barrier(CLK_LOCAL_MEM_FENCE);
        if(i<j && better(val[i+j],ix[i+j],val[i],ix[i])){
            val[i]=val[i+j];
            ix[i]=ix[i+j];
        }
    }
    if(!i) out[get_group_id(0)]=ix[0];
}

__kernel void select_rows(__global const float *y,__global const float *m,
                          __global uint *ids,float gap,__global uint *excluded,
                          __global const float *y2,__global const float *m2,
                          __global uint *ids2,__global uint *excluded2) {
    if(get_group_id(1)){ y=y2; m=m2; ids=ids2; excluded=excluded2; }
    int i=get_local_id(0);
    __local float s[256], val[256];
    __local uint ix[256];
    float v=-INFINITY;
    for(int j=i;j<V/256;j+=256) v=fmax(v,m[j]);
    s[i]=v;
    for(int j=128;j;j>>=1){
        barrier(CLK_LOCAL_MEM_FENCE);
        if(i<j) s[i]=fmax(s[i],s[i+j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float cutoff=s[0]-gap;
    float best=-INFINITY;
    uint id=V;
    // Fuse the first winner pass into the selection scan. Only excluded
    // rows keep their scores unchanged across refine.
    for(uint r=get_global_id(0);r<V;r+=get_global_size(0)){
        float z=y[r];
        if(z>=cutoff) ids[1+atomic_inc(ids)]=r;
        else if(better(z,r,best,id)){ best=z; id=r; }
    }
    argmax256(best,id,val,ix,excluded);
}

__kernel void refine(__global const char *bits,__global const half *scales,
                     __global const float *x,__global float *y,__global const uint *ids) {
    __local float s[L];
    for(uint j=get_group_id(0);j<ids[0];j+=get_num_groups(0)){
        uint r=ids[1+j];
        float z=reduce_sum(exact_part(bits,scales,x,r),s);
        if(!get_local_id(0)) y[r]=z;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void winner(__global const float *y,__global const uint *ids,
                     __global const uint *excluded,__global uint *token) {
    uint i=get_local_id(0);
    __local float val[256];
    __local uint ix[256];
    uint id=excluded[i];
    float best=id<V ? y[id] : -INFINITY;
    for(uint j=i;j<ids[0];j+=256){
        uint r=ids[j+1];
        float z=y[r];
        if(better(z,r,best,id)){ best=z; id=r; }
    }
    if(!i) token[1]=ids[0];
    argmax256(best,id,val,ix,token);
}

inline int4 four_dot(uint q, uint x, uint y, uint z, uint w, int4 acc) {
    uint a=unpack4(q);
    return (int4)(dot_unpacked(a,x,acc.x), dot_unpacked(a,y,acc.y),
                  dot_unpacked(a,z,acc.z), dot_unpacked(a,w,acc.w));
}


#pragma OPENCL FP_CONTRACT OFF
inline float4 project_block(__global const uint2 *bits, __global const half *scales,
                            __global const uint8 *qx, __global const float *dx,
                            int r, int i) {
    uint2 q=bits[r*L+i];
    float scale=vload_half(r*L+i,scales);
    uint8 x=qx[i], y=qx[i+L], z=qx[i+2*L], w=qx[i+3*L];
    int4 a=four_dot(q.x,x.s0,y.s0,z.s0,w.s0,(int4)0);
    int4 b=four_dot(q.y,x.s1,y.s1,z.s1,w.s1,(int4)0);
    a=four_dot(q.x>>2,x.s2,y.s2,z.s2,w.s2,a);
    b=four_dot(q.y>>2,x.s3,y.s3,z.s3,w.s3,b);
    a=four_dot(q.x>>4,x.s4,y.s4,z.s4,w.s4,a);
    b=four_dot(q.y>>4,x.s5,y.s5,z.s5,w.s5,b);
    a=four_dot(q.x>>6,x.s6,y.s6,z.s6,w.s6,a);
    b=four_dot(q.y>>6,x.s7,y.s7,z.s7,w.s7,b);
    return convert_float4(a+b)*((float4)(dx[i],dx[i+L],dx[i+2*L],dx[i+3*L])*scale);
}

inline float project_peer(float v, uint lane) {
    // permlanex16 changed proposal scores on the RX 7900 XTX.
    return as_float(__builtin_amdgcn_ds_bpermute((lane^16)*4,as_int(v)));
}

inline float project_sum(float v, uint lane) {
    // Read lane i+16 before doing the four 16-lane reductions. A right
    // rotation by 16-j reads i+j, matching the original LDS tree exactly.
    v+=project_peer(v,lane);
    #define PROJECT_ADD(j) v+=as_float(__builtin_amdgcn_update_dpp(0,as_int(v),0x120+16-(j),15,15,false))
    PROJECT_ADD(8);
    PROJECT_ADD(4);
    PROJECT_ADD(2);
    PROJECT_ADD(1);
    #undef PROJECT_ADD
    return v;
}

__attribute__((reqd_work_group_size(32,1,1)))
__kernel void four_coarse(__global const uint2 *bits, __global const half *scales,
                          __global const uint8 *qx, __global const float *dx,
                          __global float *out) {
    int i=get_local_id(0), r=4*get_group_id(0);
    float4 sum[4];
    // Finish each half for four rows while its activation blocks are live.
    #pragma unroll
    for(int j=0;j<4;++j) sum[j]=project_block(bits,scales,qx,dx,r+j,i);
    #pragma unroll
    for(int j=0;j<4;++j) sum[j]+=project_block(bits,scales,qx,dx,r+j,i+32);
    #pragma unroll
    for(int c=0;c<4;++c) {
        float4 y;
        #pragma unroll
        for(int j=0;j<4;++j) y[j]=project_sum(sum[j][c],i);
        if(!i) vstore4(y,r/4,out+c*V);
    }
}
inline int8 eight_dot(uint q, uint8 x, int8 acc) {
    const uint lut=0xaee95217u;
    uint a=__builtin_amdgcn_perm(lut,lut,q&0x03030303u);
    #pragma unroll
    for (int c=0;c<8;++c) acc[c]=dot_unpacked(a,x[c],acc[c]);
    return acc;
}

#pragma OPENCL FP_CONTRACT OFF
inline float8 project_eight(__global const uint2 *bits, __global const half *scales,
                            __global const uint8 *qx, __global const float *dx,
                            int r, int i) {
    uint2 q=bits[r*L+i];
    float scale=vload_half(r*L+i,scales);
    // Each uint8 holds 32 packed bytes from one activation.
    uint8 x0=qx[i], x1=qx[i+L], x2=qx[i+2*L], x3=qx[i+3*L];
    uint8 x4=qx[i+4*L], x5=qx[i+5*L], x6=qx[i+6*L], x7=qx[i+7*L];
    #define COLUMN(k) (uint8)(x0.k,x1.k,x2.k,x3.k,x4.k,x5.k,x6.k,x7.k)
    int8 a=eight_dot(q.x,COLUMN(s0),(int8)0);
    int8 b=eight_dot(q.y,COLUMN(s1),(int8)0);
    a=eight_dot(q.x>>2,COLUMN(s2),a);
    b=eight_dot(q.y>>2,COLUMN(s3),b);
    a=eight_dot(q.x>>4,COLUMN(s4),a);
    b=eight_dot(q.y>>4,COLUMN(s5),b);
    a=eight_dot(q.x>>6,COLUMN(s6),a);
    b=eight_dot(q.y>>6,COLUMN(s7),b);
    #undef COLUMN
    float8 d=(float8)(dx[i],dx[i+L],dx[i+2*L],dx[i+3*L],
                      dx[i+4*L],dx[i+5*L],dx[i+6*L],dx[i+7*L]);
    return convert_float8(a+b)*(d*scale);
}

__attribute__((reqd_work_group_size(32,1,1)))
__kernel void eight_coarse(__global const uint2 *bits, __global const half *scales,
                           __global const uint8 *qx, __global const float *dx,
                           __global float *out) {
    int i=get_local_id(0), r=4*get_group_id(0);
    float8 sum[4];
    #pragma unroll
    for(int j=0;j<4;++j) sum[j]=project_eight(bits,scales,qx,dx,r+j,i);
    #pragma unroll
    for(int j=0;j<4;++j) sum[j]+=project_eight(bits,scales,qx,dx,r+j,i+32);
    #pragma unroll
    for(int c=0;c<8;++c) {
        float4 y;
        #pragma unroll
        for(int j=0;j<4;++j) y[j]=project_sum(sum[j][c],i);
        if(!i) vstore4(y,r/4,out+c*V);
    }
}
#pragma OPENCL FP_CONTRACT DEFAULT
__kernel void four_maxima(__global const float *y,__global float *m,__global uint *ids) {
    int c=get_group_id(1); y+=c*V; m+=c*(V/256); ids+=c*(V+1);
    if(get_global_id(0)==0) ids[0]=0;
    __local float s[256];
    int i=get_local_id(0);
    s[i]=y[get_global_id(0)];
    for(int j=128;j;j>>=1){
        barrier(CLK_LOCAL_MEM_FENCE);
        if(i<j) s[i]=fmax(s[i],s[i+j]);
    }
    if(!i) m[get_group_id(0)]=s[0];
}

__kernel void four_select_rows(__global const float *y,__global const float *m,
                          __global uint *ids,float gap,__global uint *excluded) {
    int c=get_group_id(1); y+=c*V; m+=c*(V/256); ids+=c*(V+1); excluded+=c*256;
    int i=get_local_id(0);
    __local float s[256], val[256];
    __local uint ix[256];
    float v=-INFINITY;
    for(int j=i;j<V/256;j+=256) v=fmax(v,m[j]);
    s[i]=v;
    for(int j=128;j;j>>=1){
        barrier(CLK_LOCAL_MEM_FENCE);
        if(i<j) s[i]=fmax(s[i],s[i+j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float cutoff=s[0]-gap;
    float best=-INFINITY;
    uint id=V;
    // Fuse the first winner pass into the selection scan. Only excluded
    // rows keep their scores unchanged across refine.
    for(uint r=get_global_id(0);r<V;r+=get_global_size(0)){
        float z=y[r];
        if(z>=cutoff) ids[1+atomic_inc(ids)]=r;
        else if(better(z,r,best,id)){ best=z; id=r; }
    }
    argmax256(best,id,val,ix,excluded);
}

__kernel void four_refine(__global const char *bits,__global const half *scales,
                     __global const float *x,__global float *y,__global const uint *ids) {
    int c=get_group_id(1); x+=c*2048; y+=c*V; ids+=c*(V+1);
    __local float s[L];
    for(uint j=get_group_id(0);j<ids[0];j+=get_num_groups(0)){
        uint r=ids[1+j];
        float z=reduce_sum(exact_part(bits,scales,x,r),s);
        if(!get_local_id(0)) y[r]=z;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void four_winner(__global const float *y,__global const uint *ids,
                     __global const uint *excluded,__global uint *token) {
    int c=get_group_id(1); y+=c*V; ids+=c*(V+1); excluded+=c*256; token+=c*2;
    uint i=get_local_id(0);
    __local float val[256];
    __local uint ix[256];
    uint id=excluded[i];
    float best=id<V ? y[id] : -INFINITY;
    for(uint j=i;j<ids[0];j+=256){
        uint r=ids[j+1];
        float z=y[r];
        if(better(z,r,best,id)){ best=z; id=r; }
    }
    if(!i) token[1]=ids[0];
    argmax256(best,id,val,ix,token);
}

// The middle 32 Q8 blocks cover 1024 coordinates per row. Keep the original
// activation quantizer, two-bit codes and per-block scales. Only the final
// Q8 pass chooses a token, so scores here need only rank competing rows.
__attribute__((reqd_work_group_size(32,1,1)))
__kernel void proposal_screen(__global const uint *bits, __global const half *scales,
                              __global const uint *qx, __global const float *dx,
                              __global float *scores) {
    uint i=get_local_id(0), base=4*get_group_id(0);
    float4 result;
    #pragma unroll
    for(uint j=0;j<4;++j) {
        float a=part(bits+32,scales+16,qx+128,dx+16,base+j);
        #define DRAFT_ADD(k) a+=as_float(__builtin_amdgcn_update_dpp(0,as_int(a),0x120+(k),15,15,false))
        DRAFT_ADD(8);
        DRAFT_ADD(4);
        DRAFT_ADD(2);
        DRAFT_ADD(1);
        #undef DRAFT_ADD
        result[j]=a+project_peer(a,i);
    }
    if(!i) vstore4(result, (base%256/4)*(V/256)+base/256, scores);
}

// Each component keeps its own original bucket, tie break and reduction tree.
__kernel void proposal_pick(__global const float *scores, __global uint *ids) {
    uint g=get_group_id(0), i=get_local_id(0);
    __local float4 val[256];
    __local uint4 ix[256];
    float4 best=(float4)(-INFINITY);
    uint4 id=(uint4)(V);
    for(uint j=i;j<V/256;j+=256) {
        float4 v=vload4(g*(V/256)+j, scores);
        uint4 r=(uint4)(j*256+4*g)+(uint4)(0,1,2,3);
        int4 take=(v>best)|((v==best)&(r<id));
        best=select(best,v,take);
        id=select(id,r,take);
    }
    val[i]=best;
    ix[i]=id;
    for(uint j=128;j;j>>=1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if(i<j) {
            float4 v=val[i+j];
            uint4 r=ix[i+j];
            int4 take=(v>best)|((v==best)&(r<id));
            val[i]=best=select(best,v,take);
            ix[i]=id=select(id,r,take);
        }
    }
    if(!get_global_id(0)) ids[0]=256;
    if(!i) vstore4(id,g,ids+1);
}

__kernel void proposal_win(__global const float *scores, __global const uint *ids,
                           __global uint *out) {
    uint i=get_local_id(0), id=ids[i+1];
    __local float val[256];
    __local uint ix[256];
    const float own=scores[id];
    argmax256(own,id,val,ix,out);
#ifdef ZEN_ADAPTIVE
    // Only a ranking signal over the same 256 entries used for draft selection.
    barrier(CLK_LOCAL_MEM_FENCE);
    float top=val[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    val[i]=exp(own-top);
    for(uint j=128;j;j>>=1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if(i<j) val[i]+=val[i+j];
    }
    if(!i) out[1]=as_uint(1.f/val[0]);
#else
    if(!i) out[1]=256;
#endif
}
