// The vendor's SGEMM on the same idle card, timed the same way: 50 queued calls, then a blocking
// device->host copy. Status codes are checked - the first two drafts "measured" 868 000 and 514 000
// GFLOP/s because a failed call returns instantly.
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <dlfcn.h>
typedef void* handle_t;
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(int c,char**v){
    int D=c>1?atoi(v[1]):1024, it=c>2?atoi(v[2]):50;
    const char*RT="/usr/local/cuda-13.1/targets/x86_64-linux/lib/libcudart.so.13";
    void*hr=dlopen(RT,RTLD_NOW|RTLD_GLOBAL);
    void*h=dlopen("/usr/local/cuda-13.1/targets/x86_64-linux/lib/libcublas.so.13",RTLD_NOW|RTLD_GLOBAL);
    if(!hr||!h){printf("dlopen failed\n");return 1;}
    int(*malloc_)(void**,size_t)=dlsym(hr,"cudaMalloc");
    float(*host)(void*,const void*,size_t,int)=dlsym(hr,"cudaMemcpy"); (void)host;
    int(*mallochost)(void**,size_t)=dlsym(hr,"cudaMallocHost");
    int(*create)(handle_t*)=dlsym(h,"cublasCreate_v2");
    int(*gemm)(handle_t,int,int,int,int,int,const float*,const float*,int,const float*,int,const float*,float*,int)
        =dlsym(h,"cublasSgemm_v2");
    void*A,*B,*C; if(malloc_(&A,4L*D*D)||malloc_(&B,4L*D*D)||malloc_(&C,4L*D*D)){printf("alloc failed\n");return 1;}
    handle_t H; if(create(&H)){printf("handle failed\n");return 1;}
    float *hp; mallochost((void**)&hp,4L*D*D);
    float alpha=1.f,beta=0.f;
    int st=gemm(H,0,0,D,D,D,&alpha,(float*)A,D,(float*)B,D,&beta,(float*)C,D);
    if(st){printf("gemm status %d\n",st);return 1;}
    ((float(*)(void*,const void*,size_t,int))dlsym(hr,"cudaMemcpy"))(hp,C,4L*D*D,2);
    double t0=now();
    for(int i=0;i<it;i++){ st=gemm(H,0,0,D,D,D,&alpha,(float*)A,D,(float*)B,D,&beta,(float*)C,D);
        if(st){printf("gemm status %d at %d\n",st,i);return 1;} }
    ((float(*)(void*,const void*,size_t,int))dlsym(hr,"cudaMemcpy"))(hp,C,4L*D*D,2);
    double per=(now()-t0)/it;
    printf("cuBLAS %d^3: %.3f ms  %.1f GFLOP/s\n", D, per*1e3, 2.0*D*D*(double)D/per/1e9);
    return 0;
}
