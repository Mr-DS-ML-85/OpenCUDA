// Two aggregate cases that both used to be wrong, in ONE module (which is itself the multi-kernel feature).
//
// kv : a by-value `uint2` parameter - v.x is the LOW 32 bits of the parameter, v.y the HIGH, so 1*100+2 = 102.
// ka : a 12-byte `uint3` RETURNED by a helper and held in a local - t.x*100+t.z with a=5 is 500+7 = 507.
//      A struct local's size is the SUM of its members; taking the largest (right for a union) made it one
//      register, so the three writes overwrote each other and the kernel returned 0 without any error.
__global__ void kv(const uint2 v, unsigned * o) { o[0] = v.x * 100u + v.y; }

static __device__ uint3 make3(unsigned a) { uint3 v; v.x = a; v.y = a + 1u; v.z = a + 2u; return v; }

__global__ void ka(unsigned * o) { uint3 t = make3(5u); o[0] = t.x * 100u + t.z; }
