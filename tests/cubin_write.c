// cubin_write — otxas stage 1. Emits a loadable cubin from encoded instruction words.
//
// Instruction words come from ocgen/src/sass.rs (MOV32I, EXIT - vendor-exact per spec/oc-0016).
// Attribute blocks are the measured bytes of spec/oc-0023 §11. No vendor tool is involved in
// building or verifying this file.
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
static const uint64_t EXIT_W = 0x18000000001c003cull;

// .nv.info - module-wide, carries EIATTR_REGCOUNT (spec/oc-0023 §11)
static const unsigned char NVINFO[48] = {
 0x04,0x2f,0x08,0x00,0x05,0x00,0x00,0x00,0x28,0x00,0x00,0x00,
 0x04,0x23,0x08,0x00,0x05,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
 0x04,0x12,0x08,0x00,0x05,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
 0x04,0x11,0x08,0x00,0x05,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
};
// .nv.info.<entry> - per-kernel, carries EIATTR_CUDA_API_VERSION = 0x72
static const unsigned char NVINFO_K[52] = {
 0x04,0x37,0x04,0x00,0x72,0x00,0x00,0x00,0x04,0x0a,0x08,0x00,0x03,0x00,0x00,0x00,
 0x40,0x01,0x08,0x00,0x03,0x19,0x08,0x00,0x04,0x17,0x0c,0x00,0x00,0x00,0x00,0x00,
 0x00,0x00,0x00,0x00,0x00,0xf0,0x21,0x00,0x03,0x1b,0xff,0x00,0x04,0x1c,0x04,0x00,
 0x68,0x00,0x00,0x00,
};

#define NSEC 8
#define SHF_CUDA 0x100000ul

static size_t write_cubin(const char *path, const char *entry,
                          const uint64_t *words, size_t nwords) {
    const size_t text_sz = nwords * 8;
    char nm[6][64];
    snprintf(nm[0], 64, ".text.%s", entry);
    snprintf(nm[1], 64, ".nv.info.%s", entry);
    snprintf(nm[2], 64, ".nv.constant0.%s", entry);
    strcpy(nm[3], ".nv.info"); strcpy(nm[4], ".shstrtab"); strcpy(nm[5], ".symtab");

    char shstr[384]; size_t o = 0, on[6];
    shstr[o++] = 0;
    for (int i = 0; i < 6; i++) { on[i] = o; strcpy(shstr + o, nm[i]); o += strlen(nm[i]) + 1; }
    const size_t shstr_sz = o;
    char strtab[64]; strtab[0] = 0; strcpy(strtab + 1, entry);
    const size_t strtab_sz = strlen(entry) + 2;
    const size_t sym_sz = 2 * sizeof(Elf64_Sym);

    size_t off_text = sizeof(Elf64_Ehdr);
    size_t off_nv   = off_text + text_sz;            // .nv.info
    size_t off_nvk  = off_nv + sizeof NVINFO;        // .nv.info.<entry>
    size_t off_shs  = off_nvk + sizeof NVINFO_K;
    size_t off_sym  = (off_shs + shstr_sz + 7) & ~(size_t)7;
    size_t off_str  = off_sym + sym_sz;
    size_t off_sh   = (off_str + strtab_sz + 7) & ~(size_t)7;
    size_t total    = off_sh + NSEC * sizeof(Elf64_Shdr);

    unsigned char *b = calloc(1, total);
    Elf64_Ehdr *eh = (Elf64_Ehdr *)b;
    memcpy(eh->e_ident, ELFMAG, SELFMAG);
    eh->e_ident[EI_CLASS] = ELFCLASS64; eh->e_ident[EI_DATA] = ELFDATA2LSB;
    eh->e_ident[EI_VERSION] = EV_CURRENT;
    eh->e_type = ET_REL; eh->e_machine = 190; eh->e_version = EV_CURRENT;
    eh->e_flags = 0x35;                              // SM version: sm_35
    eh->e_shoff = off_sh; eh->e_ehsize = sizeof(Elf64_Ehdr);
    eh->e_shentsize = sizeof(Elf64_Shdr); eh->e_shnum = NSEC; eh->e_shstrndx = 5;

    memcpy(b + off_text, words, text_sz);
    memcpy(b + off_nv,  NVINFO,   sizeof NVINFO);
    memcpy(b + off_nvk, NVINFO_K, sizeof NVINFO_K);
    memcpy(b + off_shs, shstr, shstr_sz);
    memcpy(b + off_str, strtab, strtab_sz);

    Elf64_Sym *sy = (Elf64_Sym *)(b + off_sym);
    sy[1].st_name = 1; sy[1].st_info = ELF64_ST_INFO(STB_GLOBAL, STT_FUNC);
    sy[1].st_shndx = 1; sy[1].st_value = 0; sy[1].st_size = text_sz;

    Elf64_Shdr *sh = (Elf64_Shdr *)(b + off_sh);
    sh[1].sh_name = (uint32_t)on[0]; sh[1].sh_type = SHT_PROGBITS;
    sh[1].sh_flags = SHF_ALLOC | SHF_EXECINSTR | SHF_CUDA;   // 0x100006, measured
    sh[1].sh_offset = off_text; sh[1].sh_size = text_sz; sh[1].sh_addralign = 0x40;
    sh[3].sh_name = (uint32_t)on[3]; sh[3].sh_type = SHT_PROGBITS;
    sh[3].sh_flags = SHF_CUDA;
    sh[3].sh_offset = off_nv; sh[3].sh_size = sizeof NVINFO; sh[3].sh_addralign = 4;
    sh[2].sh_name = (uint32_t)on[1]; sh[2].sh_type = SHT_PROGBITS;
    sh[2].sh_flags = SHF_CUDA;
    sh[2].sh_offset = off_nvk; sh[2].sh_size = sizeof NVINFO_K; sh[2].sh_addralign = 4;
    sh[4].sh_name = (uint32_t)on[2]; sh[4].sh_type = SHT_PROGBITS;
    sh[4].sh_flags = SHF_ALLOC | SHF_EXECINSTR | SHF_CUDA;
    sh[4].sh_addr = 0x7000005; sh[4].sh_offset = off_nvk + sizeof NVINFO_K;
    sh[4].sh_size = 0; sh[4].sh_addralign = 8;               // no parameters
    sh[5].sh_name = (uint32_t)on[4]; sh[5].sh_type = SHT_STRTAB;
    sh[5].sh_offset = off_shs; sh[5].sh_size = shstr_sz; sh[5].sh_addralign = 1;
    sh[6].sh_name = (uint32_t)on[5]; sh[6].sh_type = SHT_SYMTAB;
    sh[6].sh_offset = off_sym; sh[6].sh_size = sym_sz; sh[6].sh_link = 7; sh[6].sh_info = 1;
    sh[6].sh_addralign = 8; sh[6].sh_entsize = sizeof(Elf64_Sym);
    sh[7].sh_type = SHT_STRTAB;
    sh[7].sh_offset = off_str; sh[7].sh_size = strtab_sz; sh[7].sh_addralign = 1;

    FILE *f = fopen(path, "wb");
    if (!f) { free(b); return 0; }
    fwrite(b, 1, total, f); fclose(f); free(b);
    return total;
}

int main(void) {
    uint64_t words[2] = { mov32i(2, 42), EXIT_W };
    size_t n = write_cubin("/tmp/min.cubin", "oc_min", words, 2);
    printf("wrote /tmp/min.cubin (%zu bytes, 2 words, 8 sections)\n", n);
    oc_init();
    FILE *f = fopen("/tmp/min.cubin", "rb");
    static char buf[8192];
    size_t len = fread(buf, 1, sizeof buf, f); fclose(f);
    oc_module *m = oc_module_load(buf, len);
    if (!m) { printf("LOAD FAILED: %s\noc_last_error=%s\n", oc_last_error(), ""); return 1; }
    printf("driver accepted the cubin\n");
    void *fn = oc_module_fn(m, "oc_min");
    if (!fn) { printf("FUNCTION LOOKUP FAILED: %s\n", oc_last_error()); return 1; }
    printf("resolved entry\n");
    if (oc_run3(fn, 1, 1, 1, 32, 1, 1, 0, NULL)) { printf("LAUNCH FAILED\n"); return 1; }
    oc_sync();
    printf("launched and synchronised\nPASS\n");
    return 0;
}
