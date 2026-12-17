# nvrtc options: acting on them, or refusing them by name

## Artifact

`libonvrtc.so` — our `nvrtcCompileProgram` (`onvrtc/src/lib.rs`), called the way an application calls it. The
options a real CUDA application passes were read from llama.cpp's build and from the CUDA toolkit's own usage; the
set covered here is `-arch` / `--gpu-architecture`, `-D`, `-I`, `--fmad`, `--std`, `-G`, `-lineinfo`,
`--use_fast_math`.

Gate: `tests/onvrtc_options_test.sh`.

## Method

For each option, one of two outcomes must be **observable**, and the gate asserts which:

1. it changes what is compiled (compared as PTX text, or by a named `.target`), or
2. it is refused: `NVRTC_ERROR_INVALID_OPTION` returned **and** the log names the option and the reason.

Anything that is accepted with no observable effect fails the gate. That is the whole point: this module used to log
`options accepted: --gpu-architecture=sm_35` and then emit PTX for **sm_80**.

## Findings

| option | behaviour | proven by |
|---|---|---|
| `-arch=sm_XX`, `--gpu-architecture=sm_XX`, `compute_XX` | sets `.target` | `.target sm_80` → `.target sm_35` |
| `-arch=sm_120` (unknown to this backend) | refused by name | error 8 + log names the flag |
| `-D NAME[=VALUE]` | substituted into the source before parsing | `-DN=8` and `-DN=16` give different PTX; the same source without `-D` fails `unknown variable N` |
| `-I`, `--fmad`, `--std`, `-G`, `-lineinfo`, `--use_fast_math`, unknown flags, bare file names | refused by name with a reason | each returns 8 and names itself in the log |

Two limits of this implementation, stated rather than implied: `-D` is **whole-word textual substitution**, not a
preprocessor (no `#ifdef`, no function-like macros, no recursion); and the accepted architecture list is the set this
backend can emit a `.target` for (`sm_35 … sm_89`), not everything nvcc knows.

## Evidence

`tests/onvrtc_options_test.sh` prints one `PASS` line per case: 1 baseline, 1 arch effect, 1 arch refusal, 1 `-D`
effect (two compilations compared), 4 refusals. Exit 0 only when all of them hold.

## Refutations

* **"Recording an option in the log means honouring it."** Refuted by the old code itself: the log said sm_35 while
  the PTX said sm_80. A log line asserting the opposite of the behaviour is worse than no log line.
* **"Refusing broke compatibility."** It did not: an option we cannot honour is one whose *silent absence* changes
  the meaning of a build (a `-D` that never lands, an arch that is not the one requested). Returning
  `NVRTC_ERROR_INVALID_OPTION` lets a caller see the boundary instead of shipping a binary that quietly differs.

## Open

* `-D` should become a real preprocessor before any non-trivial CUDA source is claimed to build.
* `--fmad=false` is refused, so a caller cannot turn contraction off. If a kernel's numerics depend on it, the
  honest outcome is the refusal that exists today.
