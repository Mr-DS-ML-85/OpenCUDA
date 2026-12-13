// cubin_write — otxas stage 1: emit a loadable cubin from encoded instruction words.
//
// No vendor tool is used to build or verify this. The .text words come from
// ocgen/src/sass.rs (MOV32I and EXIT, both verified vendor-exact in spec/oc-0016);
// the .nv.info bytes are the 48 measured in spec/oc-0023 §8. The test is whether the
// driver will load it and run it.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "ocabi.h"
#include "ocrt.h"

#include <elf.h>

// MOV32I dst, imm  ==  0x74000000001fc002 | dst<<2 | imm<<23   (spec/oc-0016 §7)
static uint64_t mov32i(uint8_t dst, uint32_t imm) {
    return 0x74000000001fc002ull | ((uint64_t)(dst & 0xff) << 2) | ((uint64_t)imm << 23);
}
static const uint64_t EXIT_W = 0x18000000001c003cull;   // measured, spec/oc-0016 §13

static const unsigned char NVINFO[48] = {
    0x04,0x2f,0x08,0x00, 0x05,0x00,0x00,0x00, 0x28,0x00,0x00,0x00,
    0x04,0x23,0x08,0x00, 0x05,0x00,0x00,0x00, 0x00,0x00,0x00,0x00,
    0x04,0x12,0x08,0x00, 0x05,0x00,0x00,0x00, 0x00,0x00,0x00,0x00,
    0x04,0x11,0x08,0x00, 0x05,0x00,0x00,0x00, 0x00,0x00,0x00,0x00,
};

static size_t write_cubin(const char *path, const char *entry, const uint64_t *words, size_t nwords) {
    const size_t text_sz = nwords * 8;
    // Sections are per-kernel: ptxas emits .text.<entry>, .nv.info.<entry> and
    // .nv.constant0.<entry>, not flat names. Measured from a real cubin.
    char sec_text[64], sec_info[64], sec_const[64];
    snprintf(sec_text,  sizeof sec_text,  ".text.%s", entry);
    snprintf(sec_info,  sizeof sec_info,  ".nv.info.%s", entry);
    snprintf(sec_const, sizeof sec_const, ".nv.constant0.%s", entry);
    char shstr[256];
    size_t o = 0;
    shstr[o++] = 0;
    size_t o_text = o; memcpy(shstr+o, sec_text, strlen(sec_text)+1); o += strlen(sec_text)+1;
    size_t o_info = o; memcpy(shstr+o, sec_info, strlen(sec_info)+1); o += strlen(sec_info)+1;
    size_t o_const= o; memcpy(shstr+o, sec_const, strlen(sec_const)+1); o += strlen(sec_const)+1;
    size_t o_shstr= o; memcpy(shstr+o, ".shstrtab", 10); o += 10;
    size_t o_sym  = o; memcpy(shstr+o, ".symtab", 8); o += 8;
    size_t o_str  = o; memcpy(shstr+o, ".strtab", 8); o += 8;
    const size_t shstr_sz = o;
    char strtab[64]; strtab[0]=0; strcpy(strtab+1, entry);
    const size_t strtab_sz = strlen(entry) + 2;
    const size_t sym_sz = 2 * sizeof(Elf64_Sym);

    size_t off_text = sizeof(Elf64_Ehdr);
    size_t off_nvinfo = off_text + text_sz;
    size_t off_shstr = off_nvinfo + sizeof NVINFO;
    size_t off_sym = (off_shstr + shstr_sz + 7) & ~(size_t)7;
    size_t off_str = off_sym + sym_sz;
    size_t off_sh = (off_str + strtab_sz + 7) & ~(size_t)7;
    size_t total = off_sh + 6 * sizeof(Elf64_Shdr);

    unsigned char *b = calloc(1, total);
    Elf64_Ehdr *eh = (Elf64_Ehdr *)b;
    memcpy(eh->e_ident, ELFMAG, SELFMAG);
    eh->e_ident[EI_CLASS] = ELFCLASS64;
    eh->e_ident[EI_DATA] = ELFDATA2LSB;
    eh->e_ident[EI_VERSION] = EV_CURRENT;
    eh->e_type = ET_REL;
    eh->e_machine = 190;               // EM_CUDA
    eh->e_version = EV_CURRENT;
    eh->e_flags = 0x35;                // SM version, sm_35
    eh->e_shoff = off_sh;
    eh->e_ehsize = sizeof(Elf64_Ehdr);
    eh->e_shentsize = sizeof(Elf64_Shdr);
    eh->e_shnum = 6;
    eh->e_shstrndx = 3;

    memcpy(b + off_text, words, text_sz);
    memcpy(b + off_nvinfo, NVINFO, sizeof NVINFO);
    memcpy(b + off_shstr, shstr, shstr_sz);
    memcpy(b + off_str, strtab, strtab_sz);

    Elf64_Sym *syms = (Elf64_Sym *)(b + off_sym);
    syms[1].st_name = 1;
    syms[1].st_info = ELF64_ST_INFO(STB_GLOBAL, STT_FUNC);
    syms[1].st_shndx = 1;
    syms[1].st_value = 0;
    syms[1].st_size = text_sz;

    Elf64_Shdr *sh = (Elf64_Shdr *)(b + off_sh);
    // 1 .text.<entry>
    sh[1].sh_name = (uint32_t)o_text;
    sh[1].sh_type = SHT_PROGBITS;
    sh[1].sh_flags = SHF_ALLOC | SHF_EXECINSTR;
    sh[1].sh_offset = off_text; sh[1].sh_size = text_sz;
    sh[1].sh_addralign = 8;
    // 2 .nv.info
    sh[2].sh_name = (uint32_t)o_info;
    sh[2].sh_type = SHT_PROGBITS;
    sh[2].sh_offset = off_nvinfo; sh[2].sh_size = sizeof NVINFO;
    sh[2].sh_addralign = 4;
    // 3 .shstrtab
    sh[3].sh_name = (uint32_t)o_shstr;
    sh[3].sh_type = SHT_STRTAB;
    sh[3].sh_offset = off_shstr; sh[3].sh_size = shstr_sz;
    sh[3].sh_addralign = 1;
    // 4 .symtab
    sh[4].sh_name = (uint32_t)o_sym;
    sh[4].sh_type = SHT_SYMTAB;
    sh[4].sh_offset = off_sym; sh[4].sh_size = sym_sz;
    sh[4].sh_link = 5;                 // -> .strtab
    sh[4].sh_info = 1;                 // first global
    sh[4].sh_addralign = 8;
    sh[4].sh_entsize = sizeof(Elf64_Sym);
    // 5 .strtab
    sh[5].sh_name = (uint32_t)o_str;
    sh[5].sh_type = SHT_STRTAB;
    sh[5].sh_offset = off_str; sh[5].sh_size = strtab_sz;
    sh[5].sh_addralign = 1;

    FILE *f = fopen(path, "wb");
    if (!f) { free(b); return 0; }
    fwrite(b, 1, total, f);
    fclose(f);
    free(b);
    return total;
}

int main(void) {
    uint64_t words[2] = { mov32i(2, 42), EXIT_W };
    size_t n = write_cubin("/tmp/min.cubin", "oc_min", words, 2);
    printf("wrote /tmp/min.cubin, %zu bytes, %zu instruction words\n", n, (size_t)2);

    oc_init();
    FILE *f = fopen("/tmp/min.cubin", "rb");
    static char buf[4096];
    size_t len = fread(buf, 1, sizeof buf, f);
    fclose(f);

    oc_module *m = oc_module_load(buf, len);
    if (!m) { printf("LOAD FAILED: %s\n", oc_last_error()); return 1; }
    printf("driver accepted the cubin\n");

    void *fn = oc_module_fn(m, "oc_min");
    if (!fn) { printf("FUNCTION LOOKUP FAILED: %s\n", oc_last_error()); return 1; }
    printf("resolved entry 'oc_min'\n");

    int rc = oc_run3(fn, 1, 1, 1, 32, 1, 1, 0, NULL);
    if (rc) { printf("LAUNCH FAILED rc=%d\n", rc); return 1; }
    oc_sync();
    printf("launched and synchronised\nPASS\n");
    return 0;
}
