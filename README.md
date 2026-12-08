# seedhunt-gpu — 12-word Electrum seed hunter, CUDA version

Same search as `seedhunt-cpu`, one candidate per GPU thread. No dependencies beyond CUDA.

```
12 words -> Electrum version check -> PBKDF2-HMAC-SHA512 (2048 rounds)
         -> BIP32 m/84'/0'/0'/0/0 -> secp256k1 -> SHA-256 -> RIPEMD-160 -> compare 20 bytes
```

All the crypto (SHA-512, SHA-256, RIPEMD-160, HMAC, PBKDF2, secp256k1 with a precomputed
fixed-base table) is written inline in the `.cu` file.

## Build

Check what card you have:

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

Then pick the arch flag to match:

| card | compute capability | flag |
|---|---|---|
| GTX 1070 / 1080 (Pascal) | 6.1 | `-arch=sm_61` |
| T500, GTX 16xx, RTX 20xx (Turing) | 7.5 | `-arch=sm_75` |
| RTX 30xx / 40xx | 8.6 / 8.9 | `-arch=sm_86` / `-arch=sm_89` |

```bash
nvcc -O3 -arch=sm_61 -o seedhunt-gpu seedhunt-gpu.cu      # GTX 1070, CUDA 11.8
nvcc -O3 -arch=sm_75 -o seedhunt-gpu seedhunt-gpu.cu      # this laptop
```

One binary for several cards:

```bash
nvcc -O3 -gencode arch=compute_61,code=sm_61 -gencode arch=compute_75,code=sm_75 \
     -o seedhunt-gpu seedhunt-gpu.cu
```

### Ubuntu without root: a minimal toolkit

The full CUDA installer is ~4 GB and wants root. With the driver already installed, all this
program needs is `nvcc` plus the runtime headers and `libcudart_static.a`, which is about 80 MB of
debs unpacked into your home directory. Nothing is registered with `apt`, so an existing CUDA
install (an LLM stack pinned to 11.8, say) stays exactly as it is, and the two can sit side by side.

| card | arch | toolkit | deb repo |
|---|---|---|---|
| T500, GTX 16xx, RTX 20xx and newer | sm_75 | CUDA 12.9 | `ubuntu2404` |
| GTX 1070 / 1080 (Pascal) | sm_61 | CUDA 11.8 | `ubuntu2204` |

Package names carry the version twice (`cuda-nvcc-12-9_12.9.86-1`); list the directory to get the
current suffixes if a download 404s:

```bash
curl -s https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/ \
  | grep -oE 'cuda-(nvcc|cudart|cudart-dev|driver-dev|crt|nvvm|cccl)-12-9[^"]*\.deb' | sort -u
```

**CUDA 12.9 for sm_75** (what this laptop uses):

```bash
base=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64
mkdir -p $HOME/.local /tmp/cudadeb && cd /tmp/cudadeb
for f in cuda-nvcc-12-9_12.9.86-1 cuda-crt-12-9_12.9.86-1 cuda-nvvm-12-9_12.9.86-1 \
         cuda-cudart-12-9_12.9.79-1 cuda-cudart-dev-12-9_12.9.79-1 \
         cuda-driver-dev-12-9_12.9.79-1 cuda-cccl-12-9_12.9.27-1; do
    curl -sLO $base/${f}_amd64.deb
    dpkg-deb -x ${f}_amd64.deb $HOME/.local
done
ln -sfn $HOME/.local/usr/local/cuda-12.9 $HOME/.local/cuda
$HOME/.local/cuda/bin/nvcc --version     # release 12.9, V12.9.86
```

The debs keep their `usr/local/cuda-X.Y` layout, so unpacking both toolkits into the same
`$HOME/.local` puts them side by side without touching each other.

**CUDA 11.8 for sm_61** (Pascal; the line LLM stacks still use on those cards):

```bash
base=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64
mkdir -p $HOME/.local /tmp/cudadeb && cd /tmp/cudadeb
for f in cuda-nvcc-11-8_11.8.89-1 cuda-cudart-11-8_11.8.89-1 cuda-cudart-dev-11-8_11.8.89-1 \
         cuda-driver-dev-11-8_11.8.89-1 cuda-cccl-11-8_11.8.89-1; do
    curl -sLO $base/${f}_amd64.deb
    dpkg-deb -x ${f}_amd64.deb $HOME/.local
done
ln -sfn $HOME/.local/usr/local/cuda-11.8 $HOME/.local/cuda-11.8
$HOME/.local/cuda-11.8/bin/nvcc --version   # release 11.8, V11.8.89
```

Two wrinkles with 11.8, both verified here on Ubuntu 24.04:

- Its `.deb` set has no separate `crt` or `nvvm` package (they are new in 12.x), so the list above is
  three debs shorter.
- `nvcc` 11.8 accepts a host compiler up to **gcc 11**. Ubuntu 24.04 ships gcc 13, which gives

  ```
  #error -- unsupported GNU version! gcc versions later than 11 are not supported!
  ```

  Install gcc 11 alongside and point `nvcc` at it. `-allow-unsupported-compiler` is not a real fix:
  it silences that check and then glibc 2.39's headers fail on `_Float32`.

  ```bash
  sudo apt install gcc-11 g++-11        # 22.04 already has 11, so this is 24.04 only
  ~/.local/cuda-11.8/bin/nvcc -O3 -arch=sm_61 -ccbin g++-11 -o seedhunt-gpu seedhunt-gpu.cu
  ```

CUDA 12.9 still compiles `-arch=sm_61` (with a "deprecated GPU target" warning), so on a Pascal box
you only need 11.8 when the rest of your stack is pinned to it, as LLM runtimes usually are. Both
paths are verified: 12.9 with system gcc 13 on sm_75, 11.8 with gcc-11 on sm_61.

Then build as usual — `~/.local/cuda/bin/nvcc -O3 -arch=sm_75 -o seedhunt-gpu seedhunt-gpu.cu` — or
name the prefix directly (`~/.local/cuda-11.8/bin/nvcc ... -ccbin g++-11`) when you keep both.

Want one binary for both cards? Add PTX so a Pascal build also runs on newer hardware, where the
driver JITs it:

```bash
~/.local/cuda-11.8/bin/nvcc -O3 -gencode arch=compute_61,code=[sm_61,compute_61] \
    -ccbin g++-11 -o seedhunt-gpu seedhunt-gpu.cu
```

Sizes, if you care: 12.9 downloads 81 MB and unpacks to 345 MB; 11.8 downloads 44 MB and unpacks to
179 MB. Delete the `_amd64.deb` files afterwards.

Keep `english.txt` next to the binary (or point at it with `--wordlist`).

### Windows 11

The same `.cu` file builds on Windows 11 with nvcc. On sm_61 cards nvcc hands the C++ half to MSVC,
so the C++ build tools have to be present:

1. Install the **Visual Studio Installer 2022** and select **Desktop development with C++**
   (the "C++ build tools" workload). MSVC is what nvcc uses as its host compiler.
2. Add the folder containing `cl.exe` to `PATH`. It lives under
   `C:\Program Files\Microsoft Visual Studio\2022\<edition>\VC\Tools\MSVC\<version>\bin\Hostx64\x64`,
   e.g.

```
set PATH=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64;%PATH%
```

3. Build from a normal Command Prompt (or an "x64 Native Tools" prompt):

```
nvcc -O3 -arch=sm_61 -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -o seedhunt-gpu seedhunt-gpu.cu
```

The two extra flags are for CUDA 11.8 paired with a newer Visual Studio 2022 toolset, which is the
combination you get today: `-allow-unsupported-compiler` stops nvcc 11.8 rejecting the newer MSVC,
and `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH` stops the STL headers failing the same check. With a
toolset the toolkit officially supports (or CUDA 12.x) the plain command works.

`nvcc` picks up `cl.exe` from `PATH`; if it reports `Cannot find compiler 'cl.exe' in PATH`, the
version folder above is wrong — open `...\VC\Tools\MSVC` and use the folder name you see there.

The prebuilt `seedhunt-gpu` in this folder links the CUDA runtime statically, so it runs with no
`LD_LIBRARY_PATH` and no CUDA installation. If you build where CUDA lives in a non-standard place,
add the static runtime the same way:

```bash
clang++ -x cuda --cuda-path=$CUDA --cuda-gpu-arch=sm_75 -O3 -o seedhunt-gpu seedhunt-gpu.cu \
        -x none $CUDA/lib/libcudart_static.a -lpthread -ldl -lrt
```

## Run

```bash
./seedhunt-gpu                  # search, resumes from seedhuntgpu.state
./seedhunt-gpu --reset          # start over
./seedhunt-gpu --selftest       # print crypto test vectors
./seedhunt-gpu --verify "twelve words here"
./seedhunt-gpu --target HEX40   # check a different wallet (40 hex chars of its hash160)
./seedhunt-gpu --chunk N        # candidates per launch (default 4M)
./seedhunt-gpu --repeat         # allow the same word twice in one phrase
./seedhunt-gpu --distinct       # require 12 different words (the default)
./seedhunt-gpu --type segwit    # only derive segwit seeds (any|standard|segwit|2fa|2fa_segwit)
./seedhunt-gpu --no-filter      # derive every phrase instead of screening first
```

Ctrl-C stops after the current batch and saves progress; rerunning continues.

### Wallet type filter

Electrum stores no checksum in a seed. Instead it hashes the phrase with a fixed key and demands the
digest start with a tag that names the wallet type:

| digest starts with | wallet type | chance |
|---|---|---|
| `01` | standard | 1 in 256 |
| `100` | segwit | 1 in 4096 |
| `101` | 2FA (TrustedCoin) | 1 in 4096 |
| `102` | 2FA segwit | 1 in 4096 |

1/256 + 1/4096 = 17/4096, which is the 1-in-241 quoted below. Every other phrase is not a seed
at all, so a one-microsecond hash rules it out before the 0.4 ms derivation.

If you know which wallet the seed came from, say so and the screen stops deriving the other types:

```bash
./seedhunt-gpu --type segwit     # 1 phrase in 4096 survives, and every one is a segwit seed
./seedhunt-gpu --type any        # default: standard or segwit
```

`--type segwit` measured here at **20.4 M phrases/s against 9.5 M/s for `--type any`**, because the
derive stage stops being the bottleneck — 2.1x more segwit seeds tested per second. The default
`any` covers standard and segwit seeds; `2fa` and `2fa_segwit` exist for completeness but need the
TrustedCoin service, so puzzle wallets rarely use them.

`--verify "twelve words"` prints the type of any phrase, so you can check a suspected seed.

### Repeated words: on or off

By default the 12 words of a phrase are all different, so `abandon abandon …` never comes up. That
shrinks the search space by 3.2 %, from 2048^12 = 5.44e39 phrases to 2048·2047·…·2037 = 5.27e39, and
costs nothing in speed (measured: same phrases/s either way — a duplicate index turns up in 3.2 % of
draws and gets redrawn).

It does, however, make a slice of real seeds unreachable: Electrum's own `make_seed` encodes entropy
as base-2048 digits, so a genuine seed can contain the same word twice —

```bash
./seedhunt-gpu --repeat         # search everything Electrum can produce
./seedhunt-gpu --verify "gas join join robot pause shock tell boy parent envelope mother seminar"
```

That phrase is a valid Electrum seed; `--distinct` builds can never find it, `--repeat` builds do
(both checked here against the same `--target`). Roughly 1 seed in 31 contains a repeated word, so
use `--repeat` unless you know the seed has 12 different words.

While it runs, one line redraws in place, exactly like the CPU build:

```
2285895680 guesses | 9344429 phrases/s | 0.000000000000000000000000000042% checked | 1 in 2.4e+30 | run 0:00:14
```

It drops fields when the terminal is narrow, and keeps only the percent at 44 columns or less.
On exit you get the same numbers one last time plus the percent of the whole space:

```
space checked: 0.000000000000000000000000000042%  (1 in 2.4e+30)  |  2285895680 of 5.27e+39 phrases
```


## How it runs fast

Two phases per batch, because the two halves of the work have very different costs:

1. **Screen** (`screen_kernel`) — one thread per candidate, builds the 12 words and does the
   Electrum version-prefix hash (4 SHA-512 compressions). Only about 1 phrase in 241 passes with
   `--type any`, 1 in 4096 with `--type segwit`. This kernel is deliberately small so it runs at
   high occupancy: **~20 M phrases/s** on its own.
2. **Derive** (`derive_kernel`) — full PBKDF2 + BIP32 + secp256k1 pipeline, run only for the
   phrases that passed, with no divergence between threads: **~39 k seeds/s**.

Doing both in one kernel was 25x slower, because a warp sits idle whenever its single passing
lane grinds through 4096 PBKDF2 compressions, and the combined kernel is too big for the
instruction cache.

Screening is worth it here: 241 phrases (9.4 M/s = 26 us of work) to avoid one full derivation.
Deriving every phrase instead (`--no-filter`) tops out at 64 k phrases/s.

The two stages are close to balanced at `--type any`: 9.4 M phrases/s ÷ 241 = 39 k derivations/s
against ~39 k/s of derive capacity, so the derive stage runs hot and the screen waits on it. That is
why `--type segwit` (1 phrase in 4096) is worth twice the phrases/s: it takes derivations off the
critical path instead of adding them.

## Measured

NVIDIA T500 laptop GPU (14 SMs, compute 7.5), CUDA 12.9 ptxas, sm_75, `-O3 -arch=sm_75`, 12-word
phrases with no repeated words:

| mode | phrases/s | phrases per derivation | full seed tests/s |
|---|---|---|---|
| `--type any` (default) | 9.44 M | 241 | **39,200/s** (2.4 k of them segwit) |
| `--type segwit` | **20.1 M** | 4096 | **4,900/s**, all segwit |
| `--no-filter` (derive every phrase) | 64 k | 1 | 64,000/s, but 4095 in 4096 are phrases Electrum would reject |

The `--type segwit` figure is a real 1 h 43 m run: **124,998,647,808 phrases at 20,100,989 phrases/s**.
The others are the steady state of repeated 12-second runs on the same laptop, GPU at 66 °C / 1860 MHz.

Same work on the CPU build (i7-1185G7, 8 threads, otherwise idle): 0.50 M phrases/s with `--type any`
and 1.45 M/s with `--type segwit`, i.e. ~2,070 and ~354 seeds/s. So in segwit mode the GPU does
**~14x** the CPU on both phrases and full seed tests (19x in `--type any` mode). CPU figures sag with
background load — a browser open drops them to ~0.14 and ~0.40 M phrases/s — which is why the GPU
exists.

A GTX 1070 has 1,920 cores against this T500's 896 at higher clocks, so expect roughly 2-3x these
numbers (not measured here).

## Correctness

`./seedhunt-gpu --selftest` checks, on the GPU:

- `sha512("abc")`, `sha256("abc")`, `ripemd160("abc")`
- `pubkey(1) = G`, `pubkey(2) = 2G`
- `legal winner thank year wave sausage worth useful legal winner thank yellow` →
  hash160 `30328d69…` (same value as the independent CPU and Python implementations)

End-to-end: a phrase predicted from the RNG stream (`--master 999`, candidate 433) was set as
`--target` and the GPU found it in under a second.

## Caveats

- Recovering a genuinely random 12-word seed is still hopeless at 5.44e39 combinations; this is
  the tool that finds it in seconds if a hint ever narrows the space.
- Only the first receive address (`m/84'/0'/0'/0/0`) is compared.
- `--master N` fixes the sampling seed, which makes runs reproducible (used by the tests).
