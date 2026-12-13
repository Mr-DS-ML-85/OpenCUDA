// oc_devattr.h - CUdevice_attribute ids, PARSED FROM cuda.h, not recalled.
// Mapped so our driver and the caller agree on which question a number asks.
#ifndef OC_DEVATTR_H
#define OC_DEVATTR_H

#define OC_ATTR_MAX_THREADS_PER_BLOCK                  1
#define OC_ATTR_MAX_BLOCK_DIM_X                        2
#define OC_ATTR_MAX_BLOCK_DIM_Y                        3
#define OC_ATTR_MAX_BLOCK_DIM_Z                        4
#define OC_ATTR_MAX_GRID_DIM_X                         5
#define OC_ATTR_MAX_GRID_DIM_Y                         6
#define OC_ATTR_MAX_GRID_DIM_Z                         7
#define OC_ATTR_MAX_SHARED_MEMORY_PER_BLOCK            8
#define OC_ATTR_MAX_REGISTERS_PER_BLOCK                12
#define OC_ATTR_WARP_SIZE                              10
#define OC_ATTR_TOTAL_CONSTANT_MEMORY                  9
#define OC_ATTR_MULTIPROCESSOR_COUNT                   16
#define OC_ATTR_INTEGRATED                             18
#define OC_ATTR_CAN_MAP_HOST_MEMORY                    19
#define OC_ATTR_MAXIMUM_TEXTURE1D_WIDTH                21
#define OC_ATTR_MAXIMUM_TEXTURE2D_WIDTH                22
#define OC_ATTR_MAXIMUM_TEXTURE3D_WIDTH                24
#define OC_ATTR_SURFACE_ALIGNMENT                      30
#define OC_ATTR_CONCURRENT_KERNELS                     31
#define OC_ATTR_ECC_ENABLED                            32
#define OC_ATTR_PCI_BUS_ID                             33
#define OC_ATTR_PCI_DEVICE_ID                          34
#define OC_ATTR_PCI_DOMAIN_ID                          50
#define OC_ATTR_TCC_DRIVER                             35
#define OC_ATTR_ASYNC_ENGINE_COUNT                     40
#define OC_ATTR_UNIFIED_ADDRESSING                     41
#define OC_ATTR_L2_CACHE_SIZE                          38
#define OC_ATTR_MAX_THREADS_PER_MULTIPROCESSOR         39
#define OC_ATTR_MAX_REGISTERS_PER_MULTIPROCESSOR       82
#define OC_ATTR_MANAGED_MEMORY                         83
#define OC_ATTR_COMPUTE_CAPABILITY_MAJOR               75
#define OC_ATTR_COMPUTE_CAPABILITY_MINOR               76
#define OC_ATTR_MAXIMUM_TEXTURE2D_HEIGHT               23
#define OC_ATTR_MAX_PITCH                              11
#define OC_ATTR_TEXTURE_ALIGNMENT                      14
#define OC_ATTR_GLOBAL_MEMORY_BUS_WIDTH                37
#define OC_ATTR_TEXTURE_PITCH_ALIGNMENT                51
#define OC_ATTR_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR   81

#endif
