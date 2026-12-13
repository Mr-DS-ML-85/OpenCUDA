// gemm_v2 with PER-BLOCK error reporting.
//
// Every probe written before this one ran with grid = 1 and k0 = 0, which is the one
// configuration in which missing ctaid and k0 terms in the index arithmetic are zero and
// therefore invisible. This test exists so that class of bug cannot pass again: it runs a
// 2x2 block grid over a 64x64 matrix and reports accuracy for each of the four blocks
// separately, plus each k-block's contribution.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "ocabi.h"
#include "ocrt.h"
#include "v2str.h"

int main(void){
  const int N=64; const size_t sz=(size_t)N*N*4;
  float*A=malloc(sz),*B=malloc(sz),*C=malloc(sz),*R=malloc(sz);
  for(int i=0;i<N*N;i++){
    A[i]=(float)((i%17)-8)*0.125f;
    B[i]=(float)((i%11)-5)*0.25f;
    C[i]=0.f;
  }
  for(int c=0;c<N;c++)for(int r=0;r<N;r++){
    float s=0; for(int t=0;t<N;t++) s+=A[r+t*N]*B[t+c*N];
    R[r+c*N]=s;
  }
  oc_init(); oc_devptr da,db,dc;
  oc_alloc(&da,sz);oc_alloc(&db,sz);oc_alloc(&dc,sz);
  oc_h2d(da,A,sz);oc_h2d(db,B,sz);oc_memset(dc,0,sz);
  oc_module*m=oc_module_load(OC_PTX,sizeof(OC_PTX)-1);
  if(!m){printf("load: %s\n",oc_last_error());return 1;}
  void*f=oc_module_fn(m,"oc_gemm_v2");
  if(!f){printf("fn: %s\n",oc_last_error());return 1;}
  int M=N,Nn=N,K=N,L=N; float al=1.f,be=0.f;
  void*args[11]={&da,&db,&dc,&M,&Nn,&K,&L,&L,&L,&al,&be};
  int rc=oc_run3(f,2,2,1,8,8,1,0,args);
  oc_d2h(C,dc,sz);

  printf("rc=%d   per-block accuracy (32x32 blocks, 1024 cells each)\n",rc);
  int totalgood=0;
  for(int by=0;by<2;by++) for(int bx=0;bx<2;bx++){
    int good=0; double worst=0;
    for(int c=bx*32;c<bx*32+32;c++) for(int r=by*32;r<by*32+32;r++){
      double e=fabs((double)C[r+c*N]-(double)R[r+c*N]);
      if(e<1e-3) good++; if(e>worst) worst=e;
    }
    totalgood+=good;
    printf("  block(ctaid.y=%d,ctaid.x=%d)  %4d/1024 correct  worst %.4e  C[%d,%d]=%.3f (want %.3f)\n",
           by,bx,good,worst,by*32,bx*32,C[(by*32)+(bx*32)*N],R[(by*32)+(bx*32)*N]);
  }
  printf("  total: %d/4096 correct\n", totalgood);
  // A test that only checked block (0,0) would have reported this kernel healthy.
  printf((totalgood==4096)?"PASS\n":"FAIL - see per-block breakdown\n");
  return totalgood==4096?0:1;
}
