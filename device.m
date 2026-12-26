#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
int main(void){
 @autoreleasepool {
   NSArray<id<MTLDevice>> *all=MTLCopyAllDevices();
   id<MTLDevice> d=MTLCreateSystemDefaultDevice();
   printf("Metal devices=%lu default=%s\n",(unsigned long)all.count,d?[d.name UTF8String]:"none");
   if(!d)return 42;
   id<MTLCommandQueue> q=[d newCommandQueue];
   id<MTLCommandBuffer> b=[q commandBuffer];
   if(!b)return 43;
   [b commit];[b waitUntilCompleted];
   return b.status==MTLCommandBufferStatusCompleted?0:44;
 }
}
