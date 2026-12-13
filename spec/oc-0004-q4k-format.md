# Spec oc-0004 — Q4_K block format (256 weights, 4.5 bits/weight)

**Class:** interface fact (public GGUF format layout). No vendor implementation was read for the
*values* below; the layout is a container format whose fields are described in the public
specification. Our decoder is written from this document and then **verified bit-exactly against a
black-box oracle** (§4) rather than trusted.

## 1. Block layout — 144 bytes per 256 weights

```
offset  size  field     meaning
------  ----  --------  -------------------------------------------------------
0       2     d         f16 super-block scale, multiplies the 6-bit sub-scales
2       2     dmin      f16 super-block min,  multiplies the 6-bit sub-mins
4       12    scales    8 sub-block scale/min pairs packed as 6-bit fields
16      128   qs        256 four-bit quants, two per byte
------  ----
total   144   => 144*8/256 = 4.5 bits per weight
```

A block holds **8 sub-blocks of 32 weights**. Each sub-block `g` has two 6-bit values: scale `sc[g]`
and min `mn[g]`.

Dequantisation:

```
y[i] = (d * sc[g]) * q[i] - (dmin * mn[g])      where g = i / 32
```

Note the two super-scales play different roles: `d` scales the quantised *weight*, `dmin` scales the
quantised *offset*. Both are f16, which is why a block can represent a signal with a large DC bias.

## 2. The 6-bit packing (12 bytes → 16 six-bit values)

Twelve bytes carry sixteen 6-bit values, so four bytes are split. Let `k[0..11]` be the bytes.

For sub-blocks `j = 0..3`:

```
sc[j] = k[j]     & 0x3F
mn[j] = k[j + 4] & 0x3F
```

For sub-blocks `j = 4..7`:

```
sc[j] = (k[j + 4] & 0x0F) | ((k[j - 4] >> 6) << 4)
mn[j] = (k[j + 4] >> 4)   | ((k[j]     >> 6) << 4)
```

Read this as: `k[0..7]` hold the low 6 bits of `sc[0..7]`and `mn[0..7]`; the **high 2 bits** of
`k[0..3]` extend `sc[4..7]` and the high 2 bits of `k[4..7]` extend `mn[4..7]`. The low and high
nibbles of `k[8..11]` therefore hold the top parts of four scales and four mins respectively.

## 3. Quant nibble order

The 128 `qs` bytes are consumed in 32-byte strides covering 64 weights each:

```
q[64*b + 32*a + l] =   (byte 32*b + l) & 0x0F     when a == 0
                       (byte 32*b + l) >> 4       when a == 1
```

i.e. within every 64-weight window, the **low** nibbles of the 32 bytes are the first 32 weights and
the **high** nibbles are the next 32. This is what makes a byte's two nibbles land 32 apart, not
adjacent — a decoder that assumes adjacent nibbles produces a permutation-broken result that still
looks numerically plausible, which is why §4 exists.

## 4. Verification: black-box oracle, no copied code

A decoder for a packed format can be wrong in ways that survive casual testing (nibble order, scale
index, byte order). So our decoder is compared against the reference implementation used by
llama.cpp as a **behavioural oracle only**:

- `tests/q4k_gen.c` — builds deterministic pseudo-random blocks and prints **our** dequantisation.
- `tests/q4k_oracle.c` — links the MIT-licensed `ggml-quants` and prints **its** dequantisation of
  the same bytes.
- The test passes only if the two float streams are **byte-identical**.

The oracle is not a dependency: it lives in `tests/`, is never shipped, and nothing links against it.
It exists to make the claim "we implement Q4_K" falsifiable.

## 5. Why 4.5 bits is not free

The first 4 bytes are scales, so as blocks shrink the fixed cost dominates:

| weights/block | scale bytes | payload bytes | bits/weight |
|---:|---:|---:|---:|
| 256 (Q4_K) | 16 | 128 | **4.50** |
| 128 | 16 | 64 | 5.00 |
| 64 | 16 | 32 | 6.00 |

Doubling the super-block size from 128 to 256 weights is what buys most of the ratio — which is why
Q4_K's 8-sub-block hierarchy exists at all, and why a naive "4-bit" claim (which ignores scales)
overstates a real file's compression by ~12 %.
