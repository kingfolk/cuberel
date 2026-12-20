#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cstring>
#include <cstdio>
using Clock=std::chrono::steady_clock;
int main(){@autoreleasepool{
 auto device=MTLCreateSystemDefaultDevice();auto queue=[device newCommandQueue];NSError*err=nil;
 auto lib=[device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; kernel void stream(device const uint*x[[buffer(0)]],device uint*y[[buffer(1)]],uint i[[thread_position_in_grid]]) {y[i]=x[i]+1;} kernel void empty(device uint*y[[buffer(0)]],uint i[[thread_position_in_grid]]) {if(i==0)y[0]+=1;}" options:nil error:&err];
 if(!lib){fprintf(stderr,"%s\n",[[err description]UTF8String]);return 1;}
 auto pipeline=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stream"] error:&err];
 auto empty=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"empty"] error:&err];
 size_t n=16777216,bytes=n*4;
 auto a=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
 auto b=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
 auto x=(uint32_t*)[a contents];auto y=(uint32_t*)[b contents];for(size_t i=0;i<n;i++)x[i]=i;
 printf("mode,sample,bytes,wall_ms,gpu_ms,logical_GBps\n");
 for(int s=-2;s<31;s++)for(int k=0;k<3;k++){
  int mode=(k+(s+3)%3)%3;auto t=Clock::now();double gpu=0;
  if(mode==0){memcpy(y,x,bytes);asm volatile("" ::: "memory");if(y[n-1]!=n-1)return 2;}
  else{
   auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];
   [enc setComputePipelineState:mode==1?pipeline:empty];
   if(mode==1){[enc setBuffer:a offset:0 atIndex:0];[enc setBuffer:b offset:0 atIndex:1];}
   else [enc setBuffer:b offset:0 atIndex:0];
   [enc dispatchThreadgroups:MTLSizeMake(mode==1?n/256:1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[enc endEncoding];[cb commit];[cb waitUntilCompleted];
   if([cb status]!=MTLCommandBufferStatusCompleted)return 3;
   gpu=([cb GPUEndTime]-[cb GPUStartTime])*1000;
   if(mode==1&&y[n-1]!=n)return 4;
  }
  double wall=std::chrono::duration<double,std::milli>(Clock::now()-t).count();
  printf("%s,%d,%zu,%.9f,%.9f,%.6f\n",mode==0?"cpu_memcpy":mode==1?"gpu_stream":"gpu_empty",s,mode==2?0:bytes*2,wall,gpu,mode==2?0:double(bytes*2)/(mode==0?wall:gpu)/1e6);
 }
 return 0;
}}
