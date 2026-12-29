// Positive temperature uses the complete Q8_0 head. One wave loads each
// vocabulary row once for all W positions. Preserve the scalar refine tree.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF
#define SAMPLE_HEAD(W) \
__attribute__((reqd_work_group_size(32,1,1))) \
__kernel void logits_##W(__global const char *codes,__global const half *scales, \
                         __global const float *x,__global float *y){ \
    int i=get_local_id(0),r=get_group_id(0); \
    x+=get_group_id(1)*W*2048; y+=get_group_id(1)*W*V; \
    float sum[W]; \
    _Pragma("unroll") \
    for(int j=0;j<2;++j){ \
        int k=i+j*32; \
        float16 a=convert_float16(vload16(2*L*r+k,codes)); \
        float16 b=convert_float16(vload16(2*L*r+k+L,codes)); \
        _Pragma("unroll") \
        for(int c=0;c<W;++c){ \
            __global const float *p=x+c*2048; \
            float v=finish_block(fma(a,vload16(2*k,p),b*vload16(2*k+1,p)),scales,r*L+k); \
            sum[c]=j?sum[c]+v:v; \
        } \
    } \
    _Pragma("unroll") \
    for(int c=0;c<W;++c){float v=project_sum(sum[c],i); if(!i)y[c*V+r]=v;} \
}
SAMPLE_HEAD(1)
SAMPLE_HEAD(2)
SAMPLE_HEAD(4)

// Philox4x32-10, keyed by seed. A rejected draft never consumes a draw.
inline double gumbel(uint id,ulong pos,ulong seed) {
    uint4 c=(uint4)(id,(uint)pos,(uint)(pos>>32),0);
    uint2 k=(uint2)((uint)seed,(uint)(seed>>32));
    for(int i=0;i<10;++i){
        uint a=0xd2511f53u,b=0xcd9e8d57u;
        c=(uint4)(mul_hi(b,c.z)^c.y^k.x,b*c.z,mul_hi(a,c.x)^c.w^k.y,a*c.x);
        k+=(uint2)(0x9e3779b9u,0xbb67ae85u);
    }
    // Midpoints of 2^52 buckets keep both logarithms finite.
    double u=((double)c.x+((double)(c.y>>12)+0.5)*0x1p-20)*0x1p-32;
    return -log(-log(u));
}

inline void reduce_draw(double v,uint id,__local double *s,__local uint *ix){
    uint i=get_local_id(0);
    s[i]=v;
    ix[i]=id;
    for(int j=128;j;j>>=1){
        barrier(CLK_LOCAL_MEM_FENCE);
        if(i<j && (s[i+j]>s[i] || (s[i+j]==s[i] && ix[i+j]<ix[i]))){
            s[i]=s[i+j];
            ix[i]=ix[i+j];
        }
    }
}

// MTP only proposes. Reuse the target's noise for the 256 refined draft
// candidates, leaving all 248320 tokens in the target's draw.
__kernel void draft_draw(__global const float *y,__global const uint *ids,
                         __global uint2 *out,double t,ulong seed,ulong pos){
    uint id=ids[get_local_id(0)+1];
    __local double s[256];
    __local uint ix[256];
    double z=y[id],g=gumbel(id,pos,seed);
    double v=t>1.0 ? z/t+g : z+t*g;
    reduce_draw(v,id,s,ix);
#ifdef ZEN_ADAPTIVE
    // Concentration after applying the shared noise. For depth selection only.
    barrier(CLK_LOCAL_MEM_FENCE);
    __local float weight[256];
    uint i=get_local_id(0);
    weight[i]=exp((float)(v-s[0]));
    for(uint j=128;j;j>>=1){
        barrier(CLK_LOCAL_MEM_FENCE);
        if(i<j)weight[i]+=weight[i+j];
    }
    if(!i)out[0]=(uint2)(ix[0],as_uint(1.f/weight[0]));
#else
    if(!get_local_id(0))out[0]=(uint2)(ix[0],256);
#endif
}

__kernel void draw_partial(__global const float *y,__global double *values,
                           __global uint *ids,double t,ulong seed,ulong start){
    uint row=get_group_id(1),out=row*256+get_group_id(0);
    __local double s[256];
    __local uint ix[256];
    double best=-INFINITY;
    uint id=~0u;
    for(uint r=get_global_id(0);r<V;r+=65536){
        double z=y[row*V+r],g=gumbel(r,start+row,seed);
        double v=t>1.0 ? z/t+g : z+t*g;
        if(v>best){best=v;id=r;}
    }
    reduce_draw(best,id,s,ix);
    if(!get_local_id(0)){values[out]=s[0];ids[out]=ix[0];}
}

__kernel void draw_final(__global const double *values,__global const uint *ids,
                         __global uint2 *out){
    uint row=get_group_id(1),i=row*256+get_local_id(0);
    __local double s[256];
    __local uint ix[256];
    reduce_draw(values[i],ids[i],s,ix);
    if(!get_local_id(0))out[row]=(uint2)(ix[0],0);
}
