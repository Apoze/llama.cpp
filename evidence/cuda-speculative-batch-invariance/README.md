# CUDA speculative batch invariance investigation for quantized MTP

Date: 2026-08-25

Status: diagnostic branch, not an upstream pull request

## AI assistance disclosure

AI assistance was used for code investigation, patch implementation, test orchestration, and compilation of this evidence report. The human owner must review and understand every change before publishing or discussing it upstream.

The llama.cpp policy prohibits AI-written pull request descriptions, issue comments, and reviewer responses. This file is a technical evidence archive, not text to paste into a GitHub response. Any upstream message must be written by the human owner in their own words.

## Related upstream reports

- [Issue #25618: speculative greedy output diverges from vanilla on quantized targets](https://github.com/ggml-org/llama.cpp/issues/25618)
- [Issue #27407: CUDA reproduction under batched speculative verification](https://github.com/ggml-org/llama.cpp/issues/27407)

## Summary

On an RTX 5090, greedy MTP output was deterministic but did not match the non-speculative output when the target and KV cache used quantized paths. The first confirmed CUDA differences were shape-dependent kernel and reduction choices between one-token evaluation and multi-token speculative verification.

The local patch makes vanilla and MTP output bit-identical for the tested operational range `n_max=1..3`. The deployed profile uses `n_max=2`, which was the fastest exact profile on a 384-token generation.

The patch is not a universal fix yet: `n_max>=4` still diverged in the width sweep and requires additional investigation before this work could be considered upstream-ready.

## Test environment

| Item | Value |
| --- | --- |
| Host OS | Windows 11 |
| GPU | NVIDIA GeForce RTX 5090, SM120 |
| Driver | 610.88 |
| CUDA toolkit | 13.3 (`nvcc 13.3.33`) |
| llama.cpp base | `f1357e499` |
| Build | Release, `CMAKE_CUDA_ARCHITECTURES=120` |
| CUDA Graphs | enabled |
| `GGML_CUDA_FA_ALL_QUANTS` | disabled |
| Target model | HuiHui-AI Qwen3.8 27B, `UD-IQ4_XS` |
| Architecture | `qwen35`, 65 blocks, one native next-token prediction layer |
| MTP tensor | `blk.64.nextn.eh_proj.weight`, `Q6_K` |
| KV cache | `Q8_0` K and V |
| Flash Attention | enabled |
| Server parallelism | 1 |
| Batch / ubatch | 2048 / 1024 |
| Production context | 131072 |
| Sampling for parity tests | temperature 0, top-k 1, top-p 1, min-p 0, repeat penalty 1, seed 38199 |

## Evidence before the patch

### 384-token greedy parity sweep

Base source: `f1357e499`, quantized KV, Flash Attention enabled.

| Arm | Output token SHA-256 | tok/s | Draft accepted | Matches vanilla |
| --- | --- | ---: | ---: | --- |
| vanilla | `fd56cb54f309419258c00ee84801fd5ba23ed9841b17bb848244fc5cfe62fe16` | 87.17 | n/a | yes |
| MTP `n_max=1` | `43dd1599515d39281895c66d673acab1dd3dd8be048d36177f638916ac470e9a` | 112.80 | 154 / 229 | no |
| MTP `n_max=2` | `54cfd643c4eeacd6bbf59d7e68d35c92c63da72fb307e122e1addb7e79a2ba69` | 121.05 | 192 / 379 | no |
| MTP `n_max=3` | `54cfd643c4eeacd6bbf59d7e68d35c92c63da72fb307e122e1addb7e79a2ba69` | 119.40 | 213 / 507 | no |
| MTP `n_max=4` | `0fde9154db0acd8b52301cb13c978a170d9fca7b63645f59c8b2593bcfa08503` | 107.06 | 216 / 664 | no |
| MTP `n_max=5` | `4a1c4a837f7a92cf52829206cfc02e3a41f76398fd662a02d74ce588108b04c9` | 107.27 | 221 / 799 | no |
| MTP `n_max=7` | `40ce76f9fc240a1bdd77767525348b517e67b2a7112a0723547c46f3c856f7fc` | 91.65 | 222 / 1101 | no |

The vanilla result was stable across fresh runs. MTP results were also deterministic, but their hashes differed from vanilla. This was a correctness/parity problem, not a crash or incoherent-output problem.

### Historical operational performance

Before the investigation, the operational profile used `n_max=3`, `n_min=1`, `p_min=0` and measured 146.66 tok/s versus 87.70 tok/s without MTP, a gain of 67.2 percent. That measurement showed the performance value of MTP but did not test greedy bit parity.

## Localization results

### F16 path without Flash Attention

With Flash Attention disabled and F16 KV, the first confirmed difference was in an F16 `MUL_MAT` path. In `ggml_cuda_should_use_mmvf`, the broad Ampere MMA condition executed before the more specific Ada-or-newer condition. The Ada-or-newer small-batch MMVF rule was therefore unreachable on RTX 5090.

Moving the Ada-or-newer condition before the Ampere condition made this path invariant for one to four query rows.

### Quantized Flash Attention path

After the MMVF correction, Q8 KV with Flash Attention still diverged.

Two shape-dependent boundaries were confirmed:

1. The dispatcher selected the vector kernel for one or two query rows, then selected a different family for three rows.
2. The vector path changed both `cols_per_block` and the number of parallel reduction blocks near KV tile boundaries.

These choices changed floating-point reduction order between vanilla and batched speculative verification.

## Local patch

Local branch: `fix/cuda-speculative-batch-invariance`

Base: `f1357e499`

Head: `6263445513416ef93fd5d05391299f33c64702fa`

Commits:

1. `8767ef1ca` - use MMVF for small F16 batches on Ada-or-newer NVIDIA GPUs.
2. `626344551` - stabilize the quantized Flash Attention vector kernel and reduction partition for small speculative batches.

Diff size: 4 files, 19 insertions, 8 deletions.

| File | Change |
| --- | --- |
| `ggml/src/ggml-cuda/mmvf.cu` | Evaluate the Ada-or-newer F16 MMVF rule before the generic Ampere MMA rule. |
| `ggml/src/ggml-cuda/fattn.cu` | Keep quantized Ada-or-newer query widths up to four rows on the vector kernel. |
| `ggml/src/ggml-cuda/fattn-vec.cuh` | Use one column per block for the affected quantized vector path. |
| `ggml/src/ggml-cuda/fattn-common.cuh` | Keep the small quantized vector reduction partition stable across query widths. |

The code contains no model name, model path, or Qwen-specific runtime condition. The affected conditions are NVIDIA, compute capability, tensor type, and query width.

## Evidence after the patch

### 384-token parity and `n_max` sweep

| Arm | Output token SHA-256 | tok/s | Draft accepted | Matches vanilla |
| --- | --- | ---: | ---: | --- |
| vanilla | `097f6836b9c4435875c0d1a7fa21c3d224fc36929d137dc9a485645770b2c5e5` | 88.08 | n/a | yes |
| MTP `n_max=1` | same as vanilla | 109.64 | 147 / 235 | yes |
| MTP `n_max=2` | same as vanilla | 116.57 | 183 / 400 | yes |
| MTP `n_max=3` | same as vanilla | 106.80 | 193 / 569 | yes |
| MTP `n_max=4` | `dd5c5951067c6c47c93ecae03172bd1ae8f9c58285e56f398a1e95d61ac4d50f` | 96.62 | 197 / 741 | no |
| MTP `n_max=5` | `5fcecd6c2f0d058182c813fb66dfe1a942fd70dc97f5581322267e0b380ffad9` | 97.79 | 203 / 897 | no |
| MTP `n_max=6` | `5fcecd6c2f0d058182c813fb66dfe1a942fd70dc97f5581322267e0b380ffad9` | 89.29 | 203 / 1075 | no |
| MTP `n_max=7` | `b15752585a925d511d5efa7a16fd614e2cb4ff191bfddfc525b2dee2006dd47d` | 92.91 | 225 / 1085 | no |
| MTP `n_max=8` | `1de1ece35cdd6a4e3975af8e5b9abffa5b244046587a567c0217b780ee6dc24d` | 80.22 | 213 / 1342 | no |

The fastest exact profile in this 384-token test was `n_max=2`, `n_min=1`, `p_min=0`.

### Final 384-token confirmation

| Arm | tok/s | Token hash | Content hash | Match |
| --- | ---: | --- | --- | --- |
| vanilla | 88.09 | `097f6836...cfe5` | `e5541daa...78f` | reference |
| MTP `n_max=2` | 116.70 | `097f6836...cfe5` | `e5541daa...78f` | yes |

Gain: 32.5 percent for this long generation.

### Prompt matrix

- 25 prompts.
- 3 fresh-process rounds.
- 75 paired vanilla/MTP comparisons.
- 0 mismatches.
- Vanilla mean: 86.99 tok/s.
- MTP `n_max=2` mean: 143.37 tok/s.
- Mean gain: 64.8 percent.

### Long-context parity

- Prompt size: 98,304 tokens.
- Server context allocation: 131,072.
- Vanilla and MTP token hash: `9ab120d44e60493d1ec1a27074e28ff8d0bafec320b45f5e4784aa3a839ad601`.
- Vanilla and MTP content hash: `bd8976553a2f63f1e488f87a151fafdd2c1800d76747d568a49a2e5ab9ff5bd7`.
- Result: exact match.

Only eight output tokens were requested in this long-context probe, so its output tok/s figures are not used as a general generation benchmark.

### `p_min` sweep with `n_max=2`

All tested `p_min` values remained bit-identical. `p_min=0` was fastest.

| `p_min` | tok/s |
| ---: | ---: |
| 0 | 117.32 |
| 0.10 | 114.85 |
| 0.25 | 107.97 |
| 0.50 | 81.70 |
| 0.75 | 77.57 |
| 0.90 | 73.67 |

## Regression and integration tests

### llama.cpp CUDA backend tests

Commands used:

```text
test-backend-ops.exe test -b CUDA0 -o FLASH_ATTN_EXT -j 1
test-backend-ops.exe test -b CUDA0 -o MUL_MAT -j 1
```

Results:

- Flash Attention: 2,936 / 2,936 passed.
- MUL_MAT: 1,193 / 1,193 passed.

### Runtime optimization sweep

Seven runtime profiles were tested in five fresh-process rounds. Every run produced the same output hash.

| Profile | Median tok/s | Decision |
| --- | ---: | --- |
| baseline, ubatch 1024 | 135.37 | keep |
| ubatch 512 | 136.29 | below 1 percent and inconsistent |
| ubatch 2048 | 135.96 | below 1 percent |
| threads 16 | 136.08 | below 1 percent and inconsistent |
| high priority / polling | 134.77 | no gain |
| CPU draft sampling | 132.22 | slower |
| CUDA Graphs disabled | 94.89 | about 30 percent slower |

No additional runtime setting produced a repeatable median gain above 1 percent.

## Performance comparison with the earlier operational profile

| Measurement | Vanilla | MTP | Relative gain |
| --- | ---: | ---: | ---: |
| Earlier short operational measurement, `n_max=3` | 87.70 | 146.66 | 67.2 percent |
| Patched 25-prompt mean, `n_max=2` | 86.99 | 143.37 | 64.8 percent |

The patched short-prompt MTP mean is 2.2 percent below the earlier figure, while the vanilla result also changed by 0.8 percent. These runs are not identical benchmark sets, so this small difference is not sufficient to establish a CUDA performance regression.

For the controlled 384-token sweep on the patched build, `n_max=2` was materially faster than `n_max=3` while both were exact.

## Known limitations and remaining work

1. The patch is only parity-complete for the tested `n_max=1..3` range. `n_max>=4` still diverges.
2. Physical validation was performed only on RTX 5090 / SM120. Other NVIDIA architectures were covered only by code-path inspection and existing tests.
3. No new persistent upstream regression test was added. The local real-server parity scripts are the current regression harness.
4. Nsight Compute and Nsight Systems were not installed, so localization used controlled kernel routing and tensor checkpoints instead of a full profiler trace.
5. The branch is diagnostic and has not been rebased onto any upstream commits after `f1357e499`.
6. Before any public submission, the human owner must understand and independently defend the MMVF and Flash Attention changes.

Potential next technical steps:

- Localize the first divergent operator at speculative widths five and above.
- Convert the real-server parity harness into a maintainer-approved regression test using existing test infrastructure.
- Validate the patch on at least one pre-Ada NVIDIA GPU and one Ada GPU.
- Profile SM120 with Nsight to confirm the remaining performance hotspots.

## Public evidence manifest

This evidence branch contains the CUDA correctness and performance summaries that support the report. Machine-specific deployment scripts, client credentials, raw model responses, and local paths are intentionally excluded.

| Artifact | SHA-256 |
| --- | --- |
| `f1357e499/lossless-p0-summary.json` | `720e56dc02236f5e116e72e4df464743089bbc0c182ad88bd661506709b5f9c4` |
| `fixed-partition/nmax-sweep.json` | `eab5ce315a1c641703c6010ea520f411379c3204a9f575db669cd536b2710ab7` |
| `fixed-partition/pmin-sweep.json` | `558f4dbfea54b72d0ac6bd8084bce5ad77dda55106677bcb8ba13ee9983342c3` |
| `final/lossless-summary.json` | `e7a4d2ef6ad36c3e2488291c80f7be1fd7ca7a83e3679d199ed49c839a8a0c71` |
| `prompt-matrix/results.json` | `2e20355409b2347ae7d7408b978c116ce6361b14c262f863c7e977a5d38d5fe2` |
| `long-context/results.json` | `8e5116eef61f814e0315113b87aad5ff26c7c0fd5e361bedd9ec16dc1967e948` |
| `runtime-sweep/results.json` | `fe16157fd3f058a9150d06a11d28dc694c228af7831a2f679b26405f4eb94fa8` |

The parameterized reproduction script is `scripts/run-mtp-parity.ps1`. It refuses to start when its selected port is already in use and only stops the `llama-server` process that it launches.

## Branch publication status

The corrected diagnostic branch is public at:

```text
https://github.com/Apoze/llama.cpp/tree/fix/cuda-speculative-batch-invariance
```

No upstream pull request has been opened. Any upstream message or pull request must be written and submitted manually by the human owner after reviewing the code and adding the required AI-assistance disclosure.
