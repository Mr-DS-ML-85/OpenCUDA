// A by-value aggregate parameter and its two halves. `v.x` is the LOW 32 bits of the parameter and `v.y` the HIGH,
// so o[0] = 1*100 + 2 = 102 proves both halves are read from the right place.
__global__ void kv(const uint2 v, unsigned * o) { o[0] = v.x * 100u + v.y; }
