// dp4a(b, b, 0) for b = 0x01020304 is 4*4 + 3*3 + 2*2 + 1*1 = 30. If the ISA emits the right PTX and the
// driver runs it, this prints 30; anything else means the instruction is wrong.
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
int main(int c, char**v){
    void*h=dlopen("/tmp/ocuda/libocuda.so",RTLD_NOW);
    int(*ini)(unsigned)=dlsym(h,"cuInit"); int(*al)(unsigned long long*,size_t)=dlsym(h,"cuMemAlloc_v2");
    int(*h2d)(unsigned long long,const void*,size_t)=dlsym(h,"cuMemcpyHtoD_v2");
    int(*d2h)(void*,unsigned long long,size_t)=dlsym(h,"cuMemcpyDtoH_v2");
    int(*ml)(void**,const void*)=dlsym(h,"cuModuleLoadData"); int(*mf)(void**,void*,const char*)=dlsym(h,"cuModuleGetFunction");
    int(*la)(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**)=dlsym(h,"cuLaunchKernel");
    ini(0);
    FILE*f=fopen(v[1],"rb"); fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
    char*p=malloc(n+1); if(fread(p,1,n,f)!=(size_t)n) return 1; p[n]=0; fclose(f);
    unsigned long long dA,dC; al(&dA,4); al(&dC,4);
    unsigned in=0x01020304u; h2d(dA,&in,4);
    void*m=0,*fn=0; if(ml(&m,p)){printf("load failed\n");return 1;} if(mf(&fn,m,"dp4a_check")){printf("entry missing\n");return 1;}
    void*args[]={&dA,&dC};
    if(la(fn,1,1,1,1,1,1,0,NULL,args,NULL)){printf("launch failed\n");return 1;}
    float out=0; d2h(&out,dC,4);
    printf("dp4a(0x01020304, itself) = %.0f  (expect 30)  %s\n", out, (out==30.0f)?"PASS":"FAIL");
    return out==30.0f?0:1;
}
