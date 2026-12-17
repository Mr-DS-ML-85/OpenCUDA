// A local array indexed at RUNTIME. This used to be refused ("the ISA has no local memory"): the array lived in
// registers, so only a constant index could be folded. It now lives in the LOCAL state space, which is why the
// loops below can index it with their own counter.
//
// Two facts were measured, not assumed:
//   * a `.local` frame declared at MODULE scope made the runtime reject the address (CUDA error 700, illegal);
//     declared inside the entry body it works;
//   * `cvta.local.u64` faulted the same way, `mov.u64 %rd, symbol` does not.
// sum of i*i for i in 0..4 = 0+1+4+9+16 = 30
__global__ void kla(float * o) {
    float t[8];
    for (int i = 0; i < 5; ++i) {
        t[i] = (float)(i * i);
    }
    float s = 0.0f;
    for (int i = 0; i < 5; ++i) {
        s = s + t[i];
    }
    o[0] = s;
}
