#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include "ocabi.h"
#include "ocrt.h"
#include "v2str.h"
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);
  return (double)t.tv_sec+(double)t.tv_nsec*1e-9;}
int main(int argc,char**argv){
  int N=argc>1?atoi(argv[1]):1024; int iters=argc>2?atoi(argv[2]):10;
  size_t sz=(size_t)N*N*4;
  float*A=malloc(sz),*B=malloc(sz),*C=malloc(sz),*R=malloc(sz);
  for(int i=0;i<N*N;i++){A[i]=(float)((i%17)-8)*0.125f;B[i]=(float)((i%11)-5)*0.25f;}
  oc_init(); oc_devptr da,db,dc;
  oc_alloc(&da,sz);oc_alloc(&db,sz);oc_alloc(&dc,sz);
  oc_h2d(da,A,sz);oc_h2d(db,B,sz);oc_memset(dc,0,sz);
  oc_module*m=oc_module_load(OC_PTX,sizeof(OC_PTX)-1);
  void*f=oc_module_fn(m,"oc_gemm_v2");
  if(!f){printf("fn %s\n",oc_last_error());return 1;}
  int M=N,Nn=N,K=N,L=N; float al=1.f,be=0.f;
  void*args[11]={&da,&db,&dc,&M,&Nn,&K,&L,&L,&L,&al,&be};
  unsigned g=(N+31)/32;
  oc_run3(f,g,g,1,8,8,1,0,args); oc_sync();
  double t0=now();
  for(int i=0;i<iters;i++) oc_run3(f,g,g,1,8,8,1,0,args);
  oc_sync();
  double dt=(now()-t0)/iters;
  double flop=2.0*N*N*N;
  printf("gemm_v2 %dx%dx%d: %.3f ms  ->  %.1f GFLOP/s\n",N,N,N,dt*1e3,flop/dt/1e9);
  if(N<=256){ // correctness spot-check only for small sizes
    for(int c=0;c<N;c++)for(int r=0;r<N;r++){float s=0;for(int t=0;t<N;t++)s+=A[r+t*N]*B[t+c*N];R[r+c*N]=s;}
    oc_d2h(C,dc,sz);
    double worst=0; int bad=0;
    for(int i=0;i<N*N;i++){double e=fabs(C[i]-R[i]);if(e>worst)worst=e;if(e>1e-3)bad++;}
    printf("  correctness: %d of %d wrong, worst %.4e\n",bad,N*N,worst);
  }
  return 0;
}
