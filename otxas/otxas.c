// otxas — OpenCUDA's own .otx -> cubin packager. Part of the toolkit, not a test.
//
// Emits an ELF64 cubin from instruction words encoded by ocgen/src/sass.rs. The ELF contract
// below is entirely measured from vendor cubins (spec/oc-0023):
//   ET_EXEC, e_flags 0x230523, 9 sections, per-kernel section naming,
//   .nv.info 0x30, .nv.info.<entry> 0x14, .nv.rel.action 0xd8,
//   .nv.constant0.<entry> 0x140, .text.<entry>, STO_CUDA_ENTRY on the kernel symbol.
//
// Written in C because its output is consumed by a C ABI loader and its layout is a byte
// contract; there is no abstraction to gain here, only bytes to get exactly right.
// Every byte here is either encoded by ocgen/src/sass.rs or measured from a real sm_35
// cubin (spec/oc-0023 §16-17). No vendor tool is used to build or verify it.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <elf.h>
#include "ocabi.h"
#include "ocrt.h"

static uint64_t mov32i(uint8_t dst, uint32_t imm) {
    return 0x74000000001fc002ull | ((uint64_t)(dst & 0xff) << 2) | ((uint64_t)imm << 23);
}
#define EXIT_W 0x18000000001c003cull
#define NOP_W  0x85800000001c3c02ull

// module .nv.info, 0x30 - shape from a 2-instruction vendor kernel (§17)
static const unsigned char NVINFO[48] = {
 0x04,0x2f,0x08,0x00,0x04,0x00,0x00,0x00,0x02,0x00,0x00,0x00,
 0x04,0x23,0x08,0x00,0x04,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
 0x04,0x12,0x08,0x00,0x04,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
 0x04,0x11,0x08,0x00,0x04,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
};
// .nv.info.<entry>, 0x14 - measured from ptxas on a `ret;` kernel: API 0x72,
// attr 0x1b = 0xff, attr 0x1c = 0x18 (24 registers)
static const unsigned char NVINFO_K[20] = {
 0x04,0x37,0x04,0x00,0x72,0x00,0x00,0x00,0x03,0x1b,0xff,0x00,
 0x04,0x1c,0x04,0x00,0x18,0x00,0x00,0x00,
};
// .nv.rel.action, 0xd8 - full measured CUDA_RELOCINFO body (§17)
static const unsigned char RELOC[0xd8] = {
 0x4b,0,0,0, 0,0,0,0, 0x02,0x02,0x08,0x10, 0x0a,0x2f,0x22,0x00,
 0x00,0x00,0x08,0x00,0,0,0,0, 0x00,0x00,0x08,0x08,0,0,0,0,
 0x00,0x00,0x10,0x08,0,0,0,0, 0x00,0x00,0x18,0x08,0,0,0,0,
 0x00,0x00,0x20,0x08,0,0,0,0, 0x00,0x00,0x28,0x08,0,0,0,0,
 0x00,0x00,0x30,0x08,0,0,0,0, 0x00,0x00,0x38,0x08,0,0,0,0,
 0x01,0x00,0x00,0x08,0,0,0,0, 0x01,0x00,0x08,0x08,0,0,0,0,
 0x01,0x00,0x10,0x08,0,0,0,0, 0x01,0x00,0x18,0x08,0,0,0,0,
 0x01,0x00,0x20,0x08,0,0,0,0, 0x01,0x00,0x28,0x08,0,0,0,0,
 0x01,0x00,0x30,0x08,0,0,0,0, 0x01,0x00,0x38,0x08,0,0,0,0,
 0x02,0x00,0x00,0x08,0,0,0,0, 0x02,0x00,0x08,0x08,0,0,0,0,
 0x02,0x00,0x10,0x08,0,0,0,0, 0x02,0x00,0x18,0x08,0,0,0,0,
 0x02,0x00,0x20,0x08,0,0,0,0, 0x02,0x00,0x28,0x08,0,0,0,0,
 0x02,0x00,0x30,0x08,0,0,0,0, 0x02,0x00,0x38,0x08,0,0,0,0,
 0x00,0x00,0x00,0x14, 0x2c,0x00,0x00,0x00,
};
#define NSEC 9
static const size_t TEXT_SZ = 0x40, CONST_SZ = 0x140;

static size_t write_cubin(const char *path, const char *entry,
                          const uint64_t *words, size_t nwords) {
    // String-table order copied from the vendor cubin: .shstrtab .strtab .symtab
    // .nv.info .nv.info.<e> .nv.rel.action .nv.constant0.<e> .text.<e>
    char nm[8][64];
    strcpy(nm[0],".shstrtab");                 snprintf(nm[1],64,".strtab");
    snprintf(nm[2],64,".symtab");
    snprintf(nm[3],64,".nv.info");             snprintf(nm[4],64,".nv.info.%s",entry);
    snprintf(nm[5],64,".nv.rel.action");       snprintf(nm[6],64,".nv.constant0.%s",entry);
    snprintf(nm[7],64,".text.%s",entry);
    char shstr[512]; size_t o=0, on[8]; shstr[o++]=0;
    for (int i=0;i<8;i++){ on[i]=o; strcpy(shstr+o,nm[i]); o+=strlen(nm[i])+1; }
    const size_t shstr_sz=o;
    char strtab[64]; strtab[0]=0; strcpy(strtab+1,entry);
    const size_t strtab_sz=strlen(entry)+2, sym_sz=5*sizeof(Elf64_Sym);

    size_t off_shs = sizeof(Elf64_Ehdr);
    size_t off_str = off_shs + shstr_sz;
    size_t off_sym = (off_str + strtab_sz + 7) & ~(size_t)7;
    size_t off_nv  = off_sym + sym_sz;
    size_t off_nvk = off_nv + sizeof NVINFO;
    size_t off_rel = off_nvk + sizeof NVINFO_K;
    size_t off_cst = off_rel + sizeof RELOC;
    size_t off_txt = off_cst + CONST_SZ;
    size_t off_sh  = (off_txt + TEXT_SZ + 7) & ~(size_t)7;
    size_t total   = off_sh + NSEC*sizeof(Elf64_Shdr);

    unsigned char *b = calloc(1,total);
    Elf64_Ehdr *eh=(Elf64_Ehdr*)b;
    memcpy(eh->e_ident,ELFMAG,SELFMAG);
    eh->e_ident[EI_CLASS]=ELFCLASS64; eh->e_ident[EI_DATA]=ELFDATA2LSB;
    eh->e_ident[EI_VERSION]=EV_CURRENT;
    eh->e_type=ET_EXEC; eh->e_machine=190; eh->e_version=EV_CURRENT;
    eh->e_flags=0x230523;  // low byte 0x23 = 35 = sm_35, high bits = toolkit eh->e_shoff=off_sh; eh->e_ehsize=sizeof(Elf64_Ehdr);
    eh->e_shentsize=sizeof(Elf64_Shdr); eh->e_shnum=NSEC; eh->e_shstrndx=1;

    memcpy(b+off_shs,shstr,shstr_sz); memcpy(b+off_str,strtab,strtab_sz);
    memcpy(b+off_nv,NVINFO,sizeof NVINFO); memcpy(b+off_nvk,NVINFO_K,sizeof NVINFO_K);
    memcpy(b+off_rel,RELOC,sizeof RELOC);
    uint64_t *tw=(uint64_t*)(b+off_txt);
    for (size_t i=0;i<TEXT_SZ/8;i++) tw[i]=NOP_W;
    for (size_t i=0;i<nwords;i++) tw[i]=words[i];

    Elf64_Sym *sy=(Elf64_Sym*)(b+off_sym);
    // Real cubins carry STT_SECTION symbols and .nv.info attributes index them.
    sy[1].st_info=ELF64_ST_INFO(STB_LOCAL,STT_SECTION); sy[1].st_shndx=8;   // .text
    sy[2].st_info=ELF64_ST_INFO(STB_LOCAL,STT_SECTION); sy[2].st_shndx=7;   // .constant0
    sy[3].st_info=ELF64_ST_INFO(STB_LOCAL,STT_SECTION); sy[3].st_shndx=6;   // .nv.rel.action
    sy[4].st_name=1; sy[4].st_info=ELF64_ST_INFO(STB_GLOBAL,STT_FUNC);
    sy[4].st_shndx=8; sy[4].st_size=TEXT_SZ;
    sy[4].st_other=0x8;   // STO_CUDA_ENTRY - marks this symbol as a kernel entry point.
                          // readelf shows it as "[<other>: 10]" in a vendor cubin.

    Elf64_Shdr *sh=(Elf64_Shdr*)(b+off_sh);
    // 1 .shstrtab
    sh[1].sh_name=(uint32_t)on[0]; sh[1].sh_type=SHT_STRTAB;
    sh[1].sh_offset=off_shs; sh[1].sh_size=shstr_sz; sh[1].sh_addralign=1;
    // 2 .strtab
    sh[2].sh_name=(uint32_t)on[1]; sh[2].sh_type=SHT_STRTAB;
    sh[2].sh_offset=off_str; sh[2].sh_size=strtab_sz; sh[2].sh_addralign=1;
    // 3 .symtab
    sh[3].sh_name=(uint32_t)on[2]; sh[3].sh_type=SHT_SYMTAB;
    sh[3].sh_offset=off_sym; sh[3].sh_size=sym_sz; sh[3].sh_link=2; sh[3].sh_info=4;
    sh[3].sh_addralign=8; sh[3].sh_entsize=sizeof(Elf64_Sym);
    // 4 .nv.info  (module)
    sh[4].sh_name=(uint32_t)on[3]; sh[4].sh_type=SHT_PROGBITS;
    sh[4].sh_offset=off_nv; sh[4].sh_size=sizeof NVINFO; sh[4].sh_addralign=4;
    sh[4].sh_link=3;
    // 5 .nv.info.<entry>
    sh[5].sh_name=(uint32_t)on[4]; sh[5].sh_type=SHT_PROGBITS;
    sh[5].sh_offset=off_nvk; sh[5].sh_size=sizeof NVINFO_K; sh[5].sh_addralign=4;
    sh[5].sh_link=3;
    // 6 .nv.rel.action
    sh[6].sh_name=(uint32_t)on[5]; sh[6].sh_type=SHT_PROGBITS;
    sh[6].sh_offset=off_rel; sh[6].sh_size=sizeof RELOC; sh[6].sh_addralign=8;
    // 7 .nv.constant0.<entry>
    sh[7].sh_name=(uint32_t)on[6]; sh[7].sh_type=SHT_PROGBITS;
    sh[7].sh_flags=SHF_ALLOC; sh[7].sh_addr=0x7000005;
    sh[7].sh_offset=off_cst; sh[7].sh_size=CONST_SZ; sh[7].sh_addralign=8;
    // 8 .text.<entry>
    sh[8].sh_name=(uint32_t)on[7]; sh[8].sh_type=SHT_PROGBITS;
    sh[8].sh_flags=SHF_ALLOC|SHF_EXECINSTR|0x100000;
    sh[8].sh_offset=off_txt; sh[8].sh_size=TEXT_SZ; sh[8].sh_addralign=0x40;

    FILE *f=fopen(path,"wb"); if(!f){free(b);return 0;}
    fwrite(b,1,total,f); fclose(f); free(b); return total;
}

int main(int argc, char **argv) {
    // BISECTION STEP 1 (spec/oc-0023 §23): use the vendor kernel's exact eight words.
    // If this loads, our metadata is individually fine and the fault is code+metadata
    // agreement. If it still faults, the metadata itself is inconsistent.
    const char *out = (argc > 1) ? argv[1] : "/tmp/min.cubin";
    const char *ent = (argc > 2) ? argv[2] : "oc_min";
    (void)out; (void)ent;
    uint64_t words[8] = {
        0x0800000000bc10c0ull, 0x64c03c00089c0006ull, 0xe4c03c007f9c03feull,
        EXIT_W, 0x12007ffffc1c003cull, NOP_W, NOP_W, NOP_W };
    size_t n = write_cubin(out,ent,words,8);
    printf("otxas: wrote %s (%zu bytes, 9 sections, text 0x40)\n", out, n);
    oc_init();
    FILE *f=fopen(out,"rb"); static char buf[8192];
    size_t len=fread(buf,1,sizeof buf,f); fclose(f);
    oc_module *m=oc_module_load(buf,len);
    if(!m){printf("LOAD FAILED: %s\n",oc_last_error());return 1;}
    printf("driver accepted the cubin\n");
    void *fn=oc_module_fn(m,ent);
    if(!fn){printf("ENTRY LOOKUP FAILED: %s\n",oc_last_error());return 1;}
    printf("resolved entry\n");
    if(oc_run3(fn,1,1,1,32,1,1,0,NULL)){printf("LAUNCH FAILED\n");return 1;}
    oc_sync(); printf("PASS - loaded, resolved, launched\n"); return 0;
}
