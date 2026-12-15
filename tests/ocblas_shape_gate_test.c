// Every shape the v2 kernel cannot honour must either fall back to the exact
// register-blocked kernel or refuse. It must never return a wrong answer.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "ocabi.h"
#include "ocrt.h"
const char *ocblas_gemm_kernel(void);
int main(void){
  oc_init();
  cublasHandle_t H; cublasCreate(&H);
  int shapes[][3] = {{128,128,128},{100,76,100},{64,64,48},{32,32,32},{127,63,95},{256,32,64}};
  int fails=0;
  for(int s=0;s<6;s++){
    int M=shapes[s][0],N=shapes[s][1],K=shapes[s][2];
    float*A=malloc((size_t)M*K*4),*B=malloc((size_t)K*N*4),*C=malloc((size_t)M*N*4);
    for(int i=0;i<M*K;i++)A[i]=(float)((i%7)-3)*0.5f;
    for(int i=0;i<K*N;i++)B[i]=(float)((i%5)-2)*0.25f;
    float best=0,worst=0;
    for(int c=0;c<N;c++)for(int r=0;r<M;r++){
      float sum=0; for(int t=0;t<K;t++) sum+=A[r+t*K]*B[t+c*K];
      if(fabsf(sum)>best)best=fabsf(sum); (void)worst;
    }
    oc_devptr dA,dB,dC; oc_alloc(&dA,(size_t)M*K*4);oc_alloc(&dB,(size_t)K*N*4);oc_alloc(&dC,(size_t)M*N*4);
    oc_h2d(dA,A,(size_t)M*K*4);oc_h2d(dB,B,(size_t)K*N*4);oc_memset(dC,0,(size_t)M*N*4);
    float al=1.f,be=0.f;
    cublasStatus_t st = cublasSgemm_v2(H,CUBLAS_OP_N,CUBLAS_OP_N,M,N,K,&al,
        (const float*)(uintptr_t)dA,K,(const float*)(uintptr_t)dB,K,&be,(float*)(uintptr_t)dC,M);
    int bad=0; double werr=0;
    if(st==CUBLAS_STATUS_SUCCESS){
      oc_d2h(C,dC,(size_t)M*N*4);
      for(int c=0;c<N;c++)for(int r=0;r<M;r++){
        float sum=0; for(int t=0;t<K;t++) sum+=A[r+t*K]*B[t+c*K];
        double e=fabs((double)C[r+c*M]-sum); if(e>werr)werr=e; if(e>1e-3)bad++;
      }
    }
    printf("%4dx%4dx%4d  status=%-2d  %s  %d/%d wrong, worst %.3e\n",
      M,N,K,(int)st, st==CUBLAS_STATUS_SUCCESS?"computed":"refused", bad, M*N, werr);
    if(st==CUBLAS_STATUS_SUCCESS && bad) fails++;
    free(A);free(B);free(C);
  }
  // ODD ldc: m/n/k are all tile-friendly, but ldc = M+1 puts every C column at a half-aligned
  // offset. The wide kernel's vectorised epilogue must not be selected for this, or it would store
  // 16-byte vectors into a 4-byte-aligned row - a wrong answer, not a crash.
  {
    int M=128,N=128,K=128,ldc=M+1;
    float*A=malloc((size_t)M*K*4),*B=malloc((size_t)K*N*4),*C=malloc((size_t)ldc*N*4);
    for(int i=0;i<M*K;i++)A[i]=(float)((i%7)-3)*0.5f;
    for(int i=0;i<K*N;i++)B[i]=(float)((i%5)-2)*0.25f;
    oc_devptr dA,dB,dC;
    oc_alloc(&dA,(size_t)M*K*4);oc_alloc(&dB,(size_t)K*N*4);oc_alloc(&dC,(size_t)ldc*N*4);
    oc_h2d(dA,A,(size_t)M*K*4);oc_h2d(dB,B,(size_t)K*N*4);oc_memset(dC,0,(size_t)ldc*N*4);
    float al=1.f,be=0.f;
    cublasStatus_t st = cublasSgemm_v2(H,CUBLAS_OP_N,CUBLAS_OP_N,M,N,K,&al,
        (const float*)(uintptr_t)dA,K,(const float*)(uintptr_t)dB,K,&be,(float*)(uintptr_t)dC,ldc);
    int bad=0; double werr=0;
    if(st==CUBLAS_STATUS_SUCCESS){
      oc_d2h(C,dC,(size_t)ldc*N*4);
      for(int c=0;c<N;c++)for(int r=0;r<M;r++){
        float sum=0; for(int t=0;t<K;t++) sum+=A[r+t*K]*B[t+c*K];
        double e=fabs((double)C[r+c*ldc]-sum); if(e>werr)werr=e; if(e>1e-3)bad++;
      }
    }
    printf("%4dx%4dx%4d  ldc=%d odd  status=%-2d  %s  %d/%d wrong, worst %.3e\n",
      M,N,K,ldc,(int)st, st==CUBLAS_STATUS_SUCCESS?"computed":"refused", bad, M*N, werr);
    if(st==CUBLAS_STATUS_SUCCESS && bad) fails++;
    free(A);free(B);free(C);
  }
  printf(fails? "FAIL: %d shape(s) returned WRONG ANSWERS\n" : "PASS: no shape returned a wrong answer\n", fails);
  return fails?1:0;
}
