#ifndef OCUDA_EXEC_H
#define OCUDA_EXEC_H
#include <stddef.h>
int  ocuda_exec_init(void);
int  ocuda_exec_ready(void);
const char *ocuda_exec_backend(void);
int  ocuda_exec_alloc(void **out, size_t bytes);
int  ocuda_exec_free(void *p);
int  ocuda_exec_h2d(void *dst, const void *src, size_t n);
int  ocuda_exec_d2h(void *dst, const void *src, size_t n);
int  ocuda_exec_sync(void);
void *ocuda_exec_module_load(const char *ptx);
void *ocuda_exec_module_fn(void *m, const char *name);
int  ocuda_exec_launch(void *fn, unsigned gx, unsigned gy, unsigned gz,
                       unsigned bx, unsigned by, unsigned bz, unsigned shared, void **args);
#endif
