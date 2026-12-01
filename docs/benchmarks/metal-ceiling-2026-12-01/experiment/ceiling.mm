#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <arm_neon.h>
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point a) {return std::chrono::duration<double,std::milli>(Clock::now()-a).count();}
struct Result {int64_t sum=0; uint32_t rows=0,valid=0; int32_t lo=INT_MAX,hi=INT_MIN;};
struct Partial {uint32_t low,high,rows,valid; int32_t lo,hi;};
static void merge(Result &r, const Partial &p) {
  uint64_t bits=(uint64_t(p.high)<<32)|p.low;
  int64_t v; memcpy(&v,&bits,8); r.sum+=v;r.rows+=p.rows;r.valid+=p.valid;
  r.lo=std::min(r.lo,p.lo);r.hi=std::max(r.hi,p.hi);
}
static bool eq(Result a,Result b) {return a.sum==b.sum&&a.rows==b.rows&&a.valid==b.valid&&a.lo==b.lo&&a.hi==b.hi;}
static const char *shader=R"MSL(
#include <metal_stdlib>
using namespace metal;
struct P {uint low,high,rows,valid; int lo,hi;};
struct Args {uint n,offset,groups,items,bitmap,bitoffset; int limit;};
kernel void agg(device const int *x [[buffer(0)]],device const int *y [[buffer(1)]],
 device const uint *vx [[buffer(2)]],device const uint *vy [[buffer(3)]],
 device P *out [[buffer(4)]],constant Args &a [[buffer(5)]],
 uint tid [[thread_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]],
 uint lane [[thread_index_in_simdgroup]],uint warp [[simdgroup_index_in_threadgroup]]) {
 uint low=0,high=0,nr=0,nv=0;int lo=0x7fffffff,hi=(-2147483647-1);
 // Coalesced loads, bounded groups and multiple rows per lane. Full signed I32 domain.
 for(uint j=group*256+tid;j<a.n;j+=a.groups*256) {
   uint i=j+a.offset;
   bool xv=a.bitmap ? ((reinterpret_cast<device const uchar*>(vx)[(i+a.bitoffset)>>3]>>((i+a.bitoffset)&7))&1) : vx[i]!=0;
   bool yv=a.bitmap ? ((reinterpret_cast<device const uchar*>(vy)[(i+a.bitoffset)>>3]>>((i+a.bitoffset)&7))&1) : vy[i]!=0;
   bool take=xv && x[i]<a.limit;
   nr+=uint(take);
   if(take&&yv) {
     int v=y[i];uint u=as_type<uint>(v);uint old=low;low+=u;
     high+=uint(v<0 ? 0xffffffffu:0u)+uint(low<old);
     nv++;lo=min(lo,v);hi=max(hi,v);
   }
 }
 nr=simd_sum(nr);nv=simd_sum(nv);lo=simd_min(lo);hi=simd_max(hi);
 for(uint d=16;d>0;d>>=1) {
   uint other=simd_shuffle_down(low,d),oh=simd_shuffle_down(high,d);
   uint old=low;low+=other;high+=oh+uint(low<old);
 }
 threadgroup P p[8];
 if(lane==0) p[warp]={low,high,nr,nv,lo,hi};
 threadgroup_barrier(mem_flags::mem_threadgroup);
 if(tid==0) {
   P r=p[0];
   for(uint k=1;k<8;k++){uint old=r.low;r.low+=p[k].low;r.high+=p[k].high+uint(r.low<old);r.rows+=p[k].rows;r.valid+=p[k].valid;r.lo=min(r.lo,p[k].lo);r.hi=max(r.hi,p[k].hi);}
   out[group]=r;
 }
}
kernel void stream(device const uint *x [[buffer(0)]],device uint *out [[buffer(1)]],constant uint &n [[buffer(2)]],uint i [[thread_position_in_grid]]) {if(i<n)out[i]=x[i]+1;}
)MSL";

struct Context {
 id<MTLDevice> device;id<MTLCommandQueue> queue;id<MTLComputePipelineState> pipeline;
 id<MTLBuffer> bx,by,bvx,bvy,output;
 size_t capacity=0;double gpu=0,copy=0;uint32_t groups=128;
 Context() {
  device=MTLCreateSystemDefaultDevice();if(!device){fprintf(stderr,"no Metal\n");exit(2);}
  queue=[device newCommandQueue];NSError *error=nil;
  id<MTLLibrary> lib=[device newLibraryWithSource:[NSString stringWithUTF8String:shader] options:nil error:&error];
  if(!lib){fprintf(stderr,"shader: %s\n",[[error description] UTF8String]);exit(3);}
  pipeline=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"agg"] error:&error];
  if(!pipeline){fprintf(stderr,"pipeline: %s\n",[[error description] UTF8String]);exit(4);}
  output=[device newBufferWithLength:65536*sizeof(Partial) options:MTLResourceStorageModeShared];
 }
 void reserve(size_t n) {
  if(n<=capacity)return;capacity=n;
  bx=[device newBufferWithLength:std::max(size_t(16),n*4) options:MTLResourceStorageModeShared];
  by=[device newBufferWithLength:std::max(size_t(16),n*4) options:MTLResourceStorageModeShared];
  bvx=[device newBufferWithLength:std::max(size_t(16),n*4) options:MTLResourceStorageModeShared];
  bvy=[device newBufferWithLength:std::max(size_t(16),n*4) options:MTLResourceStorageModeShared];
 }
 void upload(const int32_t*x,const int32_t*y,const void*vx,const void*vy,size_t n,bool bitmap,size_t bits=0) {
  reserve(std::max(n,size_t(4)));auto t=Clock::now();
  memcpy([bx contents],x,n*4);memcpy([by contents],y,n*4);
  size_t bytes=bitmap ? (n+bits+7)/8:n*4;
  memcpy([bvx contents],vx,bytes);memcpy([bvy contents],vy,bytes);copy=ms(t);
 }
 Result run(size_t n,bool bitmap,size_t chunk=0,size_t bitoffset=0,bool serial=false,int limit=50) {
  Result r;gpu=0;if(!n)return r;
  if(!chunk)chunk=n;
  id<MTLCommandBuffer> cb=[queue commandBuffer];
  size_t outputOffset=0;
  for(size_t off=0;off<n;off+=chunk) {
   uint32_t count=uint32_t(std::min(chunk,n-off));
   uint32_t ng=std::min(groups,(count+255)/256);
   struct {uint32_t n,offset,groups,items,bitmap,bitoffset;int32_t limit;} a={count,uint32_t(off),ng,0,uint32_t(bitmap),uint32_t(bitoffset),limit};
   id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
   [enc setComputePipelineState:pipeline];
   [enc setBuffer:bx offset:0 atIndex:0];[enc setBuffer:by offset:0 atIndex:1];
   [enc setBuffer:bvx offset:0 atIndex:2];[enc setBuffer:bvy offset:0 atIndex:3];
   [enc setBuffer:output offset:outputOffset*sizeof(Partial) atIndex:4];
   [enc setBytes:&a length:sizeof(a) atIndex:5];
   [enc dispatchThreadgroups:MTLSizeMake(ng,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
   [enc endEncoding];
   if(serial) {
    [cb commit];[cb waitUntilCompleted];check(cb);gpu+=([cb GPUEndTime]-[cb GPUStartTime])*1000;
    const Partial*p=(const Partial*)[output contents];for(uint32_t g=0;g<ng;g++)merge(r,p[g]);
    cb=off+chunk<n?[queue commandBuffer]:nil;
   }else outputOffset+=ng;
  }
  if(!serial) {
   [cb commit];[cb waitUntilCompleted];check(cb);gpu=([cb GPUEndTime]-[cb GPUStartTime])*1000;
   const Partial*p=(const Partial*)[output contents];for(size_t g=0;g<outputOffset;g++)merge(r,p[g]);
  }
  return r;
 }
 void check(id<MTLCommandBuffer> cb) {if([cb status]!=MTLCommandBufferStatusCompleted){fprintf(stderr,"GPU error: %s\n",[[[cb error]description]UTF8String]);exit(5);}}
};

static Result cpu(const int32_t*x,const int32_t*y,const uint32_t*vx,const uint32_t*vy,size_t n) {
 Result r;for(size_t i=0;i<n;i++)if(vx[i]&&x[i]<50){r.rows++;if(vy[i]){r.valid++;r.sum+=y[i];r.lo=std::min(r.lo,y[i]);r.hi=std::max(r.hi,y[i]);}}return r;
}
static Result neon(const int32_t*x,const int32_t*y,const uint32_t*vx,const uint32_t*vy,size_t n,const uint8_t*xb=nullptr,const uint8_t*yb=nullptr,size_t bitoffset=3) {
 int64x2_t sum=vdupq_n_s64(0);uint32x4_t nr=vdupq_n_u32(0),nv=nr;
 int32x4_t lo=vdupq_n_s32(INT_MAX),hi=vdupq_n_s32(INT_MIN);
 size_t i=0;for(;i+4<=n;i+=4){
  uint32x4_t xv,yv;
  if(xb){size_t b=(i+bitoffset)>>3,s=(i+bitoffset)&7;uint32_t a=xb[b],c=yb[b];if(s>4){a|=uint32_t(xb[b+1])<<8;c|=uint32_t(yb[b+1])<<8;}
   int32_t shifts[4]={0,-1,-2,-3};xv=vandq_u32(vshlq_u32(vdupq_n_u32(a>>s),vld1q_s32(shifts)),vdupq_n_u32(1));yv=vandq_u32(vshlq_u32(vdupq_n_u32(c>>s),vld1q_s32(shifts)),vdupq_n_u32(1));
  }else{xv=vld1q_u32(vx+i);yv=vld1q_u32(vy+i);}
  uint32x4_t take=vandq_u32(vcltq_s32(vld1q_s32(x+i),vdupq_n_s32(50)),vcgtq_u32(xv,vdupq_n_u32(0)));
  uint32x4_t valid=vandq_u32(take,vcgtq_u32(yv,vdupq_n_u32(0)));
  int32x4_t v=vld1q_s32(y+i),s=vbslq_s32(valid,v,vdupq_n_s32(0));
  sum=vaddq_s64(sum,vpaddlq_s32(s));nr=vsubq_u32(nr,take);nv=vsubq_u32(nv,valid);
  lo=vminq_s32(lo,vbslq_s32(valid,v,vdupq_n_s32(INT_MAX)));hi=vmaxq_s32(hi,vbslq_s32(valid,v,vdupq_n_s32(INT_MIN)));
 }
 Result r;r.sum=vaddvq_s64(sum);r.rows=vaddvq_u32(nr);r.valid=vaddvq_u32(nv);r.lo=vminvq_s32(lo);r.hi=vmaxvq_s32(hi);
 for(;i<n;i++)if((xb?((xb[(i+bitoffset)/8]>>((i+bitoffset)&7))&1):vx[i])&&x[i]<50){r.rows++;if(yb?((yb[(i+bitoffset)/8]>>((i+bitoffset)&7))&1):vy[i]){r.valid++;r.sum+=y[i];r.lo=std::min(r.lo,y[i]);r.hi=std::max(r.hi,y[i]);}}
 return r;
}

extern "C" void *ceiling_create(){return new Context();}
extern "C" int ceiling_run(void *ctx,const int32_t*x,const int32_t*y,const uint8_t*vx,const uint8_t*vy,size_t n,uint32_t bitoffset,int64_t*out,double*times) {
 @autoreleasepool {Context*c=(Context*)ctx;auto t=Clock::now();
  size_t chunk=getenv("CEILING_CHUNK_ROWS")?strtoull(getenv("CEILING_CHUNK_ROWS"),nullptr,10):n;
  if(!chunk)chunk=std::max(n,size_t(1));
  double copy=0,gpu=0;Result r;
  for(size_t off=0;off<n;off+=chunk){
   size_t count=std::min(chunk,n-off),bits=off+bitoffset;
   c->upload(x+off,y+off,vx+bits/8,vy+bits/8,count,true,bits%8);copy+=c->copy;
   Result p=c->run(count,true,0,bits%8);gpu+=c->gpu;
   r.sum+=p.sum;r.rows+=p.rows;r.valid+=p.valid;r.lo=std::min(r.lo,p.lo);r.hi=std::max(r.hi,p.hi);
  }
  out[0]=r.sum;out[1]=r.rows;out[2]=r.valid;out[3]=r.lo;out[4]=r.hi;
  times[0]=ms(t);times[1]=copy;times[2]=gpu;return 0;
 }
}

#ifndef CEILING_LIBRARY
int main(int argc,char**argv) {@autoreleasepool {
 Context c;
 if(argc>3)c.groups=atoi(argv[3]);
 size_t n=argc>1?strtoull(argv[1],0,10):1048576;int samples=argc>2?atoi(argv[2]):31;
 std::vector<int32_t>x(n),y(n);std::vector<uint32_t>vx(n),vy(n);
 std::vector<uint8_t>xb((n+10)/8),yb((n+10)/8);
 int pattern=argc>4?atoi(argv[4]):0;
 std::mt19937 rng(12345);
 for(size_t i=0;i<n;i++) {
  x[i]=(i*37)%100;y[i]=int32_t((i*31)%2001)-1000;
  vx[i]=((i*53+(i/100)*19+17)%100)>=20;vy[i]=((i*29+(i/100)*11+7)%100)>=20;
  if(pattern==1){x[i]=int(rng()%100);y[i]=int32_t(rng());vx[i]=rng()%5!=0;vy[i]=rng()%5!=0;}
  if(pattern==2)vx[i]=vy[i]=0;
  if(pattern==3){vx[i]=vy[i]=1;y[i]=INT_MIN;}
  if(pattern==4){vx[i]=vy[i]=1;y[i]=INT_MAX;}
  if(pattern==5){x[i]=99;vx[i]=vy[i]=1;}
  if(vx[i])xb[(i+3)/8]|=1u<<((i+3)%8);
  if(vy[i])yb[(i+3)/8]|=1u<<((i+3)%8);
 }
 Result expected=cpu(x.data(),y.data(),vx.data(),vy.data(),n);
 fprintf(stderr,"device=%s rows=%zu groups=%u pattern=%d expected=%lld,%u,%u,%d,%d\n",[[c.device name]UTF8String],n,c.groups,pattern,(long long)expected.sum,expected.rows,expected.valid,expected.lo,expected.hi);
 printf("rows,groups,pattern,mode,sample,wall_ms,gpu_ms,copy_ms\n");
 std::vector<std::string> modes={"cpu_scalar","cpu_neon","cpu_bitmap_neon","cpu_bitmap_neon4","bitmap_resident","bitmap_copy","dense_resident","dense_copy","bitmap_chunk256k","bitmap_serial256k"};
 for(int s=-2;s<samples;s++) {
  for(size_t k=0;k<modes.size();k++) {
   auto mode=modes[(k+std::max(s,0))%modes.size()];
   bool bmp=mode.find("bitmap")==0;
   bool iscpu=mode.find("cpu")==0;
   bool copy=mode.find("copy")!=std::string::npos;
   size_t chunk=mode.find("256k")!=std::string::npos?262144:0;
   bool serial=mode.find("serial")!=std::string::npos;
   if(!iscpu&&!copy)c.upload(x.data(),y.data(),bmp?(void*)xb.data():(void*)vx.data(),bmp?(void*)yb.data():(void*)vy.data(),n,bmp,bmp?3:0);
   auto t=Clock::now();Result r;
   if(iscpu) {
    if(mode=="cpu_bitmap_neon4") {
      Result parts[4]; Result *part=parts; const int32_t*xptr=x.data(),*yptr=y.data(); const uint8_t*xbptr=xb.data(),*ybptr=yb.data();
      dispatch_apply(4,dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE,0),^(size_t k){size_t begin=(n*k/4)/4*4,end=k==3?n:(n*(k+1)/4)/4*4;part[k]=neon(xptr+begin,yptr+begin,nullptr,nullptr,end-begin,xbptr+begin/8,ybptr+begin/8,3+begin%8);});
      for(int k=0;k<4;k++){r.sum+=parts[k].sum;r.rows+=parts[k].rows;r.valid+=parts[k].valid;r.lo=std::min(r.lo,parts[k].lo);r.hi=std::max(r.hi,parts[k].hi);}
    } else if(mode=="cpu_bitmap_neon")r=neon(x.data(),y.data(),nullptr,nullptr,n,xb.data(),yb.data());
    else r=mode=="cpu_neon"?neon(x.data(),y.data(),vx.data(),vy.data(),n):cpu(x.data(),y.data(),vx.data(),vy.data(),n);
   }
   else {if(copy)c.upload(x.data(),y.data(),bmp?(void*)xb.data():(void*)vx.data(),bmp?(void*)yb.data():(void*)vy.data(),n,bmp,bmp?3:0);r=c.run(n,bmp,chunk,bmp?3:0,serial);}
   double elapsed=ms(t);
   if(!eq(r,expected)){fprintf(stderr,"mismatch %s: %lld,%u,%u,%d,%d\n",mode.c_str(),(long long)r.sum,r.rows,r.valid,r.lo,r.hi);return 6;}
   printf("%zu,%u,%d,%s,%d,%.9f,%.9f,%.9f\n",n,c.groups,pattern,mode.c_str(),s,elapsed,iscpu?0:c.gpu,copy?c.copy:0);
  }
 }
 return 0;
}}
#endif
