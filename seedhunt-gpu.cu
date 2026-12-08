/* seedhunt-gpu.cu - CUDA version of the Electrum 12-word seed hunter.
 *
 * Same search as seedhunt.c, one candidate per GPU thread:
 *   12 words -> Electrum version check -> PBKDF2-HMAC-SHA512(2048) -> BIP32 m/84'/0'/0'/0/0
 *   -> secp256k1 (fixed-base table) -> SHA-256 -> RIPEMD-160 -> compare 20 bytes
 *
 * Build (CUDA 11.8+, GTX 1070 / T500 or newer):
 *   nvcc -O3 -arch=sm_61 -o seedhunt-gpu seedhunt-gpu.cu
 *   nvcc -O3 -arch=sm_75 -o seedhunt-gpu seedhunt-gpu.cu
 *   nvcc -O3 -gencode arch=compute_61,code=sm_61 -gencode arch=compute_75,code=sm_75 ...
 *
 * Usage:
 *   ./seedhunt-gpu                 search (resumes from seedhuntgpu.state)
 *   ./seedhunt-gpu --reset         start over
 *   ./seedhunt-gpu --selftest      print crypto test vectors
 *   ./seedhunt-gpu --verify "12 words"
 *   ./seedhunt-gpu --target HEX40  check a different address
 *   ./seedhunt-gpu --chunk N       candidates per kernel launch
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <signal.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <unistd.h>
#include <sys/ioctl.h>
#include <termios.h>
#endif
#include <cuda_runtime.h>

#define NWORDS 2048
#define BLOCK_THREADS 256

/* ------------------------------------------------------------------ device data */
__device__ char            g_word[NWORDS][12];
__device__ uint8_t         g_wlen[NWORDS];
__device__ uint8_t         g_target[20];
__device__ int             g_distinct;        /* 1 = the 12 words of a phrase all differ */
__device__ int             g_seedtype;        /* 0 any(standard+segwit) 1 standard 2 segwit 3 2fa 4 2fa_segwit */
__device__ unsigned long long g_found;         /* 0 = none, else 1 */
__device__ char            g_found_phrase[256];
__device__ uint32_t        g_tab[86][7][16];   /* [window][j-1] = j*8^window*G, affine */

static void ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); exit(1); }
}

/* ================================================================== SHA-512 */
__device__ __constant__ uint64_t K512[80] = {
    0x428a2f98d728ae22ULL,0x7137449123ef65cdULL,0xb5c0fbcfec4d3b2fULL,0xe9b5dba58189dbbcULL,
    0x3956c25bf348b538ULL,0x59f111f1b605d019ULL,0x923f82a4af194f9bULL,0xab1c5ed5da6d8118ULL,
    0xd807aa98a3030242ULL,0x12835b0145706fbeULL,0x243185be4ee4b28cULL,0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL,0x80deb1fe3b1696b1ULL,0x9bdc06a725c71235ULL,0xc19bf174cf692694ULL,
    0xe49b69c19ef14ad2ULL,0xefbe4786384f25e3ULL,0x0fc19dc68b8cd5b5ULL,0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL,0x4a7484aa6ea6e483ULL,0x5cb0a9dcbd41fbd4ULL,0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL,0xa831c66d2db43210ULL,0xb00327c898fb213fULL,0xbf597fc7beef0ee4ULL,
    0xc6e00bf33da88fc2ULL,0xd5a79147930aa725ULL,0x06ca6351e003826fULL,0x142929670a0e6e70ULL,
    0x27b70a8546d22ffcULL,0x2e1b21385c26c926ULL,0x4d2c6dfc5ac42aedULL,0x53380d139d95b3dfULL,
    0x650a73548baf63deULL,0x766a0abb3c77b2a8ULL,0x81c2c92e47edaee6ULL,0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL,0xa81a664bbc423001ULL,0xc24b8b70d0f89791ULL,0xc76c51a30654be30ULL,
    0xd192e819d6ef5218ULL,0xd69906245565a910ULL,0xf40e35855771202aULL,0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL,0x1e376c085141ab53ULL,0x2748774cdf8eeb99ULL,0x34b0bcb5e19b48a8ULL,
    0x391c0cb3c5c95a63ULL,0x4ed8aa4ae3418acbULL,0x5b9cca4f7763e373ULL,0x682e6ff3d6b2b8a3ULL,
    0x748f82ee5defb2fcULL,0x78a5636f43172f60ULL,0x84c87814a1f0ab72ULL,0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL,0xa4506cebde82bde9ULL,0xbef9a3f7b2c67915ULL,0xc67178f2e372532bULL,
    0xca273eceea26619cULL,0xd186b8c721c0c207ULL,0xeada7dd6cde0eb1eULL,0xf57d4f7fee6ed178ULL,
    0x06f067aa72176fbaULL,0x0a637dc5a2c898a6ULL,0x113f9804bef90daeULL,0x1b710b35131c471bULL,
    0x28db77f523047d84ULL,0x32caab7b40c72493ULL,0x3c9ebe0a15c9bebcULL,0x431d67c49c100d4cULL,
    0x4cc5d4becb3e42b6ULL,0x597f299cfc657e2aULL,0x5fcb6fab3ad6faecULL,0x6c44198c4a475817ULL
};
__device__ __constant__ uint64_t IV512[8] = {
    0x6a09e667f3bcc908ULL,0xbb67ae8584caa73bULL,0x3c6ef372fe94f82bULL,0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL,0x9b05688c2b3e6c1fULL,0x1f83d9abfb41bd6bULL,0x5be0cd19137e2179ULL
};

__device__ __forceinline__ uint64_t rotr64(uint64_t x, int n) { return (x >> n) | (x << (64 - n)); }

__device__ __forceinline__ void sha512_compress(uint64_t st[8], const uint8_t *p) {
    uint64_t w[16];
#pragma unroll
    for (int i = 0; i < 16; i++) {
        uint64_t v = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) v = (v << 8) | p[i*8 + j];
        w[i] = v;
    }
    uint64_t a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
#pragma unroll
    for (int i = 0; i < 80; i++) {
        uint64_t wi;
        if (i < 16) wi = w[i];
        else {
            uint64_t x = w[(i + 1) & 15], y = w[(i + 14) & 15];
            uint64_t s0 = rotr64(x, 1) ^ rotr64(x, 8) ^ (x >> 7);
            uint64_t s1 = rotr64(y, 19) ^ rotr64(y, 61) ^ (y >> 6);
            wi = w[i & 15] += s0 + w[(i + 9) & 15] + s1;
        }
        uint64_t S1 = rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41);
        uint64_t ch = (e & f) ^ ((~e) & g);
        uint64_t t1 = h + S1 + ch + K512[i] + wi;
        uint64_t S0 = rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39);
        uint64_t mj = (a & b) ^ (a & c) ^ (b & c);
        uint64_t t2 = S0 + mj;
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

/* ================================================================== SHA-256 */
__device__ __constant__ uint32_t K256[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};
__device__ __forceinline__ uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

__device__ __forceinline__ void sha256_compress(uint32_t st[8], const uint8_t *p) {
    uint32_t w[16];
#pragma unroll
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)p[i*4] << 24) | ((uint32_t)p[i*4+1] << 16) | ((uint32_t)p[i*4+2] << 8) | p[i*4+3];
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
#pragma unroll
    for (int i = 0; i < 64; i++) {
        uint32_t wi;
        if (i < 16) wi = w[i];
        else {
            uint32_t x = w[(i + 1) & 15], y = w[(i + 14) & 15];
            uint32_t s0 = rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3);
            uint32_t s1 = rotr32(y, 17) ^ rotr32(y, 19) ^ (y >> 10);
            wi = w[i & 15] += s0 + w[(i + 9) & 15] + s1;
        }
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K256[i] + wi;
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + mj;
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

/* ================================================================ RIPEMD-160 */
__device__ __constant__ uint8_t RL[80] = {
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
    7,4,13,1,10,6,15,3,12,0,9,5,2,14,11,8,
    3,10,14,4,9,15,8,1,2,7,0,6,13,11,5,12,
    1,9,11,10,0,8,12,4,13,3,7,15,14,5,6,2,
    4,0,5,9,7,12,2,10,14,1,3,8,11,6,15,13
};
__device__ __constant__ uint8_t RR[80] = {
    5,14,7,0,9,2,11,4,13,6,15,8,1,10,3,12,
    6,11,3,7,0,13,5,10,14,15,8,12,4,9,1,2,
    15,5,1,3,7,14,6,9,11,8,12,2,10,0,4,13,
    8,6,4,1,3,11,15,0,5,12,2,13,9,7,10,14,
    12,15,10,4,1,5,8,7,6,2,13,14,0,3,9,11
};
__device__ __constant__ uint8_t SL[80] = {
    11,14,15,12,5,8,7,9,11,13,14,15,6,7,9,8,
    7,6,8,13,11,9,7,15,7,12,15,9,11,7,13,12,
    11,13,6,7,14,9,13,15,14,8,13,6,5,12,7,5,
    11,12,14,15,14,15,9,8,9,14,5,6,8,6,5,12,
    9,15,5,11,6,8,13,12,5,12,13,14,11,8,5,6
};
__device__ __constant__ uint8_t SR[80] = {
    8,9,9,11,13,15,15,5,7,7,8,11,14,14,12,6,
    9,13,15,7,12,8,9,11,7,7,12,7,6,15,13,11,
    9,7,15,11,8,6,6,14,12,13,5,14,13,13,7,5,
    15,5,8,11,14,14,6,14,6,9,12,9,12,5,15,8,
    8,5,12,9,12,5,14,6,8,13,6,5,15,13,11,11
};
__device__ __forceinline__ uint32_t rol32(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

__device__ __forceinline__ uint32_t rmd_f(int j, uint32_t x, uint32_t y, uint32_t z) {
    switch (j >> 4) {
        case 0: return x ^ y ^ z;
        case 1: return (x & y) | ((~x) & z);
        case 2: return (x | (~y)) ^ z;
        case 3: return (x & z) | (y & (~z));
        default: return x ^ (y | (~z));
    }
}

__device__ __forceinline__ void ripemd160_compress(uint32_t st[5], const uint8_t *p) {
    uint32_t X[16];
#pragma unroll
    for (int i = 0; i < 16; i++)
        X[i] = (uint32_t)p[i*4] | ((uint32_t)p[i*4+1] << 8) | ((uint32_t)p[i*4+2] << 16) | ((uint32_t)p[i*4+3] << 24);
    uint32_t al = st[0], bl = st[1], cl = st[2], dl = st[3], el = st[4];
    uint32_t ar = st[0], br = st[1], cr = st[2], dr = st[3], er = st[4];
#pragma unroll
    for (int j = 0; j < 80; j++) {
        uint32_t KL = (j < 16) ? 0x00000000u : (j < 32) ? 0x5a827999u : (j < 48) ? 0x6ed9eba1u
                    : (j < 64) ? 0x8f1bbcdcu : 0xa953fd4eu;
        uint32_t KR = (j < 16) ? 0x50a28be6u : (j < 32) ? 0x5c4dd124u : (j < 48) ? 0x6d703ef3u
                    : (j < 64) ? 0x7a6d76e9u : 0x00000000u;
        uint32_t t = rol32(al + rmd_f(j, bl, cl, dl) + X[RL[j]] + KL, SL[j]) + el;
        al = el; el = dl; dl = rol32(cl, 10); cl = bl; bl = t;
        uint32_t t2 = rol32(ar + rmd_f(79 - j, br, cr, dr) + X[RR[j]] + KR, SR[j]) + er;
        ar = er; er = dr; dr = rol32(cr, 10); cr = br; br = t2;
    }
    uint32_t t = st[1] + cl + dr;
    st[1] = st[2] + dl + er;
    st[2] = st[3] + el + ar;
    st[3] = st[4] + al + br;
    st[4] = st[0] + bl + cr;
    st[0] = t;
}

/* ====================================================== SHA-512 helpers / HMAC */
/* one padded 128-byte block for a message of at most 71 bytes */
/* one padded 128-byte block for a message of at most 71 bytes; prefix_bytes counts the
 * 128-byte ipad/opad block that precedes the message inside the same hash */
__device__ __forceinline__ void pad_block(uint8_t blk[128], const uint8_t *msg, int len, int prefix_bytes) {
#pragma unroll
    for (int i = 0; i < 128; i++) blk[i] = 0;
    for (int i = 0; i < len; i++) blk[i] = msg[i];
    blk[len] = 0x80;
    uint64_t bits = (uint64_t)(prefix_bytes + len) * 8;
    for (int i = 0; i < 8; i++) blk[127 - i] = (uint8_t)(bits >> (8 * i));
}

/* digest bytes -> SHA-512 state words */
__device__ __forceinline__ void bytes_to_state(const uint8_t in[64], uint64_t st[8]) {
    for (int i = 0; i < 8; i++) {
        uint64_t v = 0;
        for (int j = 0; j < 8; j++) v = (v << 8) | in[i*8 + j];
        st[i] = v;
    }
}

/* SHA-512 state words -> digest bytes (big-endian per word) */
__device__ __forceinline__ void state_to_bytes(const uint64_t st[8], uint8_t out[64]) {
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++) out[i*8 + j] = (uint8_t)(st[i] >> (56 - 8*j));
}

/* HMAC-SHA512 where the key block is already compressed into is/os states */
__device__ __noinline__ void hmac512_states(const uint64_t is[8], const uint64_t os[8],
                                               const uint8_t *msg, int len, uint8_t out[64]) {
    uint8_t blk[128];
    pad_block(blk, msg, len, 128);
    uint64_t t[8];
#pragma unroll
    for (int i = 0; i < 8; i++) t[i] = is[i];
    sha512_compress(t, blk);
    uint8_t oblk[128], hb[64];
    state_to_bytes(t, hb);
    pad_block(oblk, hb, 64, 128);
    uint64_t u[8];
#pragma unroll
    for (int i = 0; i < 8; i++) u[i] = os[i];
    sha512_compress(u, oblk);
    state_to_bytes(u, out);
}

/* key = phrase bytes, gives the two HMAC states; key block holds up to 111 bytes */
__device__ __forceinline__ void hmac512_key_states(const uint8_t *key, int klen,
                                                   uint64_t is[8], uint64_t os[8]) {
    /* HMAC keys are zero-padded to the block size: no 0x80, no length field */
    uint8_t kb[128];
#pragma unroll
    for (int i = 0; i < 128; i++) kb[i] = 0;
    for (int i = 0; i < klen; i++) kb[i] = key[i];
#pragma unroll
    for (int i = 0; i < 8; i++) is[i] = IV512[i];
    uint8_t ip[128];
#pragma unroll
    for (int i = 0; i < 128; i++) ip[i] = kb[i] ^ 0x36;
    sha512_compress(is, ip);
#pragma unroll
    for (int i = 0; i < 8; i++) os[i] = IV512[i];
    uint8_t op[128];
#pragma unroll
    for (int i = 0; i < 128; i++) op[i] = kb[i] ^ 0x5c;
    sha512_compress(os, op);
}

/* PBKDF2-HMAC-SHA512(phrase, "electrum", 2048) */
#define PBKDF2_ITERS 2048
__device__ __noinline__ void electrum_seed(const uint8_t *phrase, int plen, uint8_t seed[64]) {
    uint64_t is[8], os[8];
    hmac512_key_states(phrase, plen, is, os);
    /* U1 = HMAC(phrase, "electrum" || 0x00000001) */
    uint8_t salt[12];
    const char *s = "electrum";
    for (int i = 0; i < 8; i++) salt[i] = (uint8_t)s[i];
    salt[8] = 0; salt[9] = 0; salt[10] = 0; salt[11] = 1;
    uint64_t u[8], acc[8], t[8];
    uint8_t u1[64];
    hmac512_states(is, os, salt, 12, u1);
    bytes_to_state(u1, u);
    for (int i = 0; i < 8; i++) acc[i] = u[i];
    uint8_t blk[128], oblk[128], ub[64], tb[64];
    for (int it = 1; it < PBKDF2_ITERS; it++) {
        state_to_bytes(u, ub);
        pad_block(blk, ub, 64, 128);
        for (int i = 0; i < 8; i++) t[i] = is[i];
        sha512_compress(t, blk);
        state_to_bytes(t, tb);
        pad_block(oblk, tb, 64, 128);
        for (int i = 0; i < 8; i++) u[i] = os[i];
        sha512_compress(u, oblk);
        for (int i = 0; i < 8; i++) acc[i] ^= u[i];
    }
    state_to_bytes(acc, seed);
}

/* ============================================================ field arithmetic */
typedef struct { uint32_t v[8]; } fe;   /* little-endian 32-bit limbs */

__device__ __constant__ uint32_t PMOD[8] = { 0xFFFFFC2Fu,0xFFFFFFFEu,0xFFFFFFFFu,0xFFFFFFFFu,
                                             0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu };

__device__ __forceinline__ void fe_zero(fe *r) {
#pragma unroll
    for (int i = 0; i < 8; i++) r->v[i] = 0;
}
__device__ __forceinline__ void fe_one(fe *r) { fe_zero(r); r->v[0] = 1; }
__device__ __forceinline__ void fe_u32(fe *r, uint32_t x) { fe_zero(r); r->v[0] = x; }

__device__ __forceinline__ int fe_cmp(const fe *a, const fe *b) {
    for (int i = 7; i >= 0; i--) {
        if (a->v[i] != b->v[i]) return a->v[i] > b->v[i] ? 1 : -1;
    }
    return 0;
}

/* r = a mod p, from 16 limbs */
__device__ __forceinline__ void fe_reduce(fe *r, const uint32_t t[16]) {
    uint32_t w[16];
#pragma unroll
    for (int i = 0; i < 16; i++) w[i] = t[i];
    for (int round = 0; round < 6; round++) {
        if (!(w[8] | w[9] | w[10] | w[11] | w[12] | w[13] | w[14] | w[15])) break;
        uint64_t acc[10];
#pragma unroll
        for (int i = 0; i < 10; i++) acc[i] = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) acc[i] = w[i];
#pragma unroll
        for (int i = 8; i < 16; i++) {
            if (w[i]) {
                acc[i-8] += (uint64_t)w[i] * 977ULL;   /* * 2^32 via the next limb */
                acc[i-7] += (uint64_t)w[i];
            }
        }
        uint32_t nw[10];
        uint64_t c = 0;
#pragma unroll
        for (int i = 0; i < 10; i++) { uint64_t v = acc[i] + c; nw[i] = (uint32_t)v; c = v >> 32; }
#pragma unroll
        for (int i = 0; i < 8; i++) w[i] = nw[i];
        w[8] = nw[8];
        w[9] = nw[9];
        w[10] = (uint32_t)c;
#pragma unroll
        for (int i = 11; i < 16; i++) w[i] = 0;
    }
#pragma unroll
    for (int i = 0; i < 8; i++) r->v[i] = w[i];
    while (fe_cmp(r, (const fe *)PMOD) >= 0) {
        uint64_t borrow = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            uint64_t cur = (uint64_t)r->v[i] - PMOD[i] - borrow;
            r->v[i] = (uint32_t)cur;
            borrow = (cur >> 63) & 1;
        }
    }
}

__device__ __forceinline__ void fe_mul(fe *r, const fe *a, const fe *b) {
    uint32_t t[16];
#pragma unroll
    for (int i = 0; i < 16; i++) t[i] = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        uint64_t carry = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            uint64_t cur = (uint64_t)a->v[i] * b->v[j] + t[i+j] + carry;
            t[i+j] = (uint32_t)cur;
            carry = cur >> 32;
        }
        t[i+8] = (uint32_t)carry;
    }
    fe_reduce(r, t);
}

__device__ __forceinline__ void fe_sqr(fe *r, const fe *a) { fe_mul(r, a, a); }

__device__ __forceinline__ void fe_add(fe *r, const fe *a, const fe *b) {
    uint64_t c = 0;
    fe o;
#pragma unroll
    for (int i = 0; i < 8; i++) { uint64_t v = (uint64_t)a->v[i] + b->v[i] + c; o.v[i] = (uint32_t)v; c = v >> 32; }
    if (c) {                       /* p = 2^256 - 0x1000003D1 */
        uint64_t v = (uint64_t)o.v[0] + 0x1000003D1ULL;
        o.v[0] = (uint32_t)v; c = v >> 32;
        for (int i = 1; i < 8 && c; i++) { v = (uint64_t)o.v[i] + c; o.v[i] = (uint32_t)v; c = v >> 32; }
    }
    while (fe_cmp(&o, (const fe *)PMOD) >= 0) {
        uint64_t borrow = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            uint64_t cur = (uint64_t)o.v[i] - PMOD[i] - borrow;
            o.v[i] = (uint32_t)cur;
            borrow = (cur >> 63) & 1;
        }
    }
    *r = o;
}

__device__ __forceinline__ void fe_sub(fe *r, const fe *a, const fe *b) {
    uint64_t borrow = 0;
    fe o;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        uint64_t cur = (uint64_t)a->v[i] - b->v[i] - borrow;
        o.v[i] = (uint32_t)cur;
        borrow = (cur >> 63) & 1;
    }
    if (borrow) {
        uint64_t c = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) { uint64_t v = (uint64_t)o.v[i] + PMOD[i] + c; o.v[i] = (uint32_t)v; c = v >> 32; }
    }
    *r = o;
}

__device__ __forceinline__ void fe_neg(fe *r, const fe *a) {
    fe z; fe_zero(&z); fe_sub(r, &z, a);
}

/* r = a^-1 (a != 0), Fermat: a^(p-2) */
__device__ void fe_inv(fe *r, const fe *a) {
    const uint32_t E[8] = { 0xFFFFFC2Du,0xFFFFFFFEu,0xFFFFFFFFu,0xFFFFFFFFu,
                            0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu };
    fe res; fe_one(&res);
    fe base = *a;
    for (int i = 0; i < 256; i++) {
        if ((E[i >> 5] >> (i & 31)) & 1u) fe_mul(&res, &res, &base);
        fe_sqr(&base, &base);
    }
    *r = res;
}

__device__ __forceinline__ void fe_from_be32(fe *r, const uint8_t b[32]) {
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int o = 28 - 4 * i;
        r->v[i] = ((uint32_t)b[o] << 24) | ((uint32_t)b[o+1] << 16) | ((uint32_t)b[o+2] << 8) | b[o+3];
    }
}
__device__ __forceinline__ void fe_to_be32(const fe *a, uint8_t b[32]) {
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int o = 28 - 4 * i;
        b[o]   = (uint8_t)(a->v[i] >> 24);
        b[o+1] = (uint8_t)(a->v[i] >> 16);
        b[o+2] = (uint8_t)(a->v[i] >> 8);
        b[o+3] = (uint8_t)(a->v[i]);
    }
}

/* ================================================================= secp256k1 */
typedef struct { fe x, y, z; } jpt;   /* Jacobian; z == 0 means infinity */

__device__ __constant__ uint32_t GX[8] = { 0x16F81798u,0x59F2815Bu,0x2DCE28D9u,0x029BFCDBu,
                                           0xCE870B07u,0x55A06295u,0xF9DCBBACu,0x79BE667Eu };
__device__ __constant__ uint32_t GY[8] = { 0xFB10D4B8u,0x9C47D08Fu,0xA6855419u,0xFD17B448u,
                                           0x0E1108A8u,0x5DA4FBFCu,0x26A3C465u,0x483ADA77u };
__device__ __constant__ uint32_t NORDER[8] = { 0xD0364141u,0xBFD25E8Cu,0xAF48A03Bu,0xBAAEDCE6u,
                                               0xFFFFFFFEu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu };

__device__ __forceinline__ void pt_set_inf(jpt *p) { fe_zero(&p->x); fe_zero(&p->y); fe_zero(&p->z); }
__device__ __forceinline__ int pt_is_inf(const jpt *p) {
    return (p->z.v[0] | p->z.v[1] | p->z.v[2] | p->z.v[3] |
            p->z.v[4] | p->z.v[5] | p->z.v[6] | p->z.v[7]) == 0;
}

__device__ void pt_double(jpt *r, const jpt *p) {
    if (pt_is_inf(p)) { *r = *p; return; }
    fe A, B, C, D, E, F, t, x3, y3, z3;
    fe_sqr(&A, &p->x);
    fe_sqr(&B, &p->y);
    fe_sqr(&C, &B);
    fe_add(&t, &p->x, &B); fe_sqr(&D, &t); fe_sub(&D, &D, &A); fe_sub(&D, &D, &C); fe_add(&D, &D, &D);
    fe_add(&E, &A, &A); fe_add(&E, &E, &A);
    fe_sqr(&F, &E);
    fe_add(&t, &D, &D); fe_sub(&x3, &F, &t);
    fe_sub(&t, &D, &x3); fe_mul(&y3, &E, &t);
    fe_add(&t, &C, &C); fe_add(&t, &t, &t); fe_add(&t, &t, &t);
    fe_sub(&y3, &y3, &t);
    fe_mul(&t, &p->y, &p->z); fe_add(&z3, &t, &t);
    r->x = x3; r->y = y3; r->z = z3;
}

/* r = p + q, q affine (z = 1) */
__device__ void pt_add_mixed(jpt *r, const jpt *p, const fe *qx, const fe *qy) {
    if (pt_is_inf(p)) {
        r->x = *qx; r->y = *qy; fe_one(&r->z);
        return;
    }
    fe z1z1, u2, s2, h, rr, hh, i, v, t, x3, y3, z3;
    fe_sqr(&z1z1, &p->z);
    fe_mul(&u2, qx, &z1z1);
    fe_mul(&t, &p->z, &z1z1);
    fe_mul(&s2, qy, &t);
    fe_sub(&h, &u2, &p->x);
    fe_sub(&rr, &s2, &p->y);
    if ((h.v[0] | h.v[1] | h.v[2] | h.v[3] | h.v[4] | h.v[5] | h.v[6] | h.v[7]) == 0) {
        if ((rr.v[0] | rr.v[1] | rr.v[2] | rr.v[3] | rr.v[4] | rr.v[5] | rr.v[6] | rr.v[7]) == 0) {
            pt_double(r, p);
            return;
        }
        pt_set_inf(r);
        return;
    }
    fe_sqr(&hh, &h);
    fe_mul(&i, &hh, &h);                       /* HHH */
    fe_mul(&v, &p->x, &hh);
    fe_sqr(&x3, &rr); fe_sub(&x3, &x3, &i); fe_sub(&x3, &x3, &v); fe_sub(&x3, &x3, &v);
    fe_sub(&t, &v, &x3); fe_mul(&y3, &rr, &t);
    fe_mul(&t, &p->y, &i); fe_sub(&y3, &y3, &t);
    fe_mul(&z3, &p->z, &h);
    r->x = x3; r->y = y3; r->z = z3;
}

__device__ void pt_to_affine(fe *ox, fe *oy, const jpt *p) {
    if (pt_is_inf(p)) { fe_zero(ox); fe_zero(oy); return; }
    fe zi, zi2, zi3;
    fe_inv(&zi, &p->z);
    fe_sqr(&zi2, &zi);
    fe_mul(&zi3, &zi2, &zi);
    fe_mul(ox, &p->x, &zi2);
    fe_mul(oy, &p->y, &zi3);
}

/* 256-bit scalar from 32 big-endian bytes */
__device__ __forceinline__ uint32_t scalar_bit(const uint8_t k[32], int i) {
    if (i > 255) return 0;                        /* 86 windows x 3 bits = 258 slots */
    return (k[31 - (i >> 3)] >> (i & 7)) & 1u;    /* i = 0 is least significant */
}
__device__ __forceinline__ uint32_t scalar_window3(const uint8_t k[32], int w) {
    uint32_t v = 0;
    for (int b = 0; b < 3; b++) v |= scalar_bit(k, 3 * w + b) << b;
    return v;
}

/* compressed public key of private key k, using the precomputed fixed-base table */
__device__ __noinline__ void pubkey33(const uint8_t k[32], uint8_t out[33]) {
    jpt acc; pt_set_inf(&acc);
#pragma unroll 1
    for (int w = 0; w < 86; w++) {
        uint32_t nib = scalar_window3(k, w);
        if (nib) {
            fe qx, qy;
#pragma unroll
            for (int i = 0; i < 8; i++) { qx.v[i] = g_tab[w][nib-1][i]; qy.v[i] = g_tab[w][nib-1][8+i]; }
            pt_add_mixed(&acc, &acc, &qx, &qy);
        }
    }
    fe ax, ay;
    pt_to_affine(&ax, &ay, &acc);
    fe_to_be32(&ax, out + 1);
    out[0] = (ay.v[0] & 1u) ? 0x03 : 0x02;
}

/* table setup: g_tab[w][j-1] = (j+1) * 8^w * G */
__global__ void setup_table(void) {
    jpt base;                       /* base = 8^w * G */
    base.x = *(const fe *)GX; base.y = *(const fe *)GY; fe_one(&base.z);
    for (int w = 0; w < 86; w++) {
        fe bx, by;
        pt_to_affine(&bx, &by, &base);
        jpt acc; pt_set_inf(&acc);
        for (int j = 1; j <= 7; j++) {
            pt_add_mixed(&acc, &acc, &bx, &by);
            fe ax, ay;
            pt_to_affine(&ax, &ay, &acc);
            for (int i = 0; i < 8; i++) { g_tab[w][j-1][i] = ax.v[i]; g_tab[w][j-1][8+i] = ay.v[i]; }
        }
        /* base *= 8 */
        jpt t;
        pt_double(&t, &base); pt_double(&t, &t); pt_double(&t, &t);
        base = t;
    }
}

/* ============================================================== BIP32 + address */
/* HMAC-SHA512 with a short key */
__device__ __forceinline__ void hmac512_key(const uint8_t *key, int klen,
                                            const uint8_t *msg, int len, uint8_t out[64]) {
    uint64_t is[8], os[8];
    hmac512_key_states(key, klen, is, os);
    hmac512_states(is, os, msg, len, out);
}

/* Electrum seed -> BIP84 m/84'/0'/0'/0/0 -> hash160 */
__device__ __noinline__ void phrase_hash160(const uint8_t *phrase, int plen, uint8_t out20[20]) {
    uint8_t seed[64];
    electrum_seed(phrase, plen, seed);

    uint8_t I[64], k[32], cc[32];
    hmac512_key((const uint8_t *)"Bitcoin seed", 12, seed, 64, I);
    for (int i = 0; i < 32; i++) { k[i] = I[i]; cc[i] = I[32 + i]; }

    static const uint32_t path[5] = { 2147483732u, 2147483648u, 2147483648u, 0u, 0u };
    for (int lvl = 0; lvl < 5; lvl++) {
        uint8_t data[37];
        int dl;
        uint32_t pi = path[lvl];
        if (pi & 0x80000000u) { data[0] = 0; for (int i = 0; i < 32; i++) data[1+i] = k[i]; dl = 33; }
        else { pubkey33(k, data); dl = 33; }
        data[dl] = (uint8_t)(pi >> 24); data[dl+1] = (uint8_t)(pi >> 16);
        data[dl+2] = (uint8_t)(pi >> 8); data[dl+3] = (uint8_t)pi;
        hmac512_key(cc, 32, data, dl + 4, I);
        /* k = (IL + kpar) mod n, all limbs little-endian */
        uint64_t carry;
        uint32_t sum[8];
        uint32_t a[8], b[8];
        for (int i = 0; i < 8; i++) {
            int o = 28 - 4*i;
            a[i] = ((uint32_t)I[o] << 24) | ((uint32_t)I[o+1] << 16) | ((uint32_t)I[o+2] << 8) | I[o+3];
            b[i] = ((uint32_t)k[o] << 24) | ((uint32_t)k[o+1] << 16) | ((uint32_t)k[o+2] << 8) | k[o+3];
        }
        carry = 0;
        for (int i = 0; i < 8; i++) {
            uint64_t v = (uint64_t)a[i] + b[i] + carry;
            sum[i] = (uint32_t)v; carry = v >> 32;
        }
        int ge = 1;
        for (int i = 7; i >= 0; i--) { if (sum[i] != NORDER[i]) { ge = sum[i] > NORDER[i]; break; } }
        if (carry || ge) {
            uint64_t borrow = 0;
            for (int i = 0; i < 8; i++) {
                uint64_t cur = (uint64_t)sum[i] - NORDER[i] - borrow;
                sum[i] = (uint32_t)cur;
                borrow = (cur >> 63) & 1;
            }
        }
        for (int i = 0; i < 8; i++) { int o = 28 - 4*i;
            k[o] = (uint8_t)(sum[i] >> 24); k[o+1] = (uint8_t)(sum[i] >> 16);
            k[o+2] = (uint8_t)(sum[i] >> 8); k[o+3] = (uint8_t)sum[i]; }
        for (int i = 0; i < 32; i++) cc[i] = I[32 + i];
    }
    uint8_t pub[33];
    pubkey33(k, pub);
    /* SHA-256 then RIPEMD-160 */
    uint8_t b1[64], b2[64];
    uint32_t s256[8] = { 0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                         0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19 };
    for (int i = 0; i < 64; i++) b1[i] = 0;
    for (int i = 0; i < 33; i++) b1[i] = pub[i];
    b1[33] = 0x80;
    b1[62] = 1; b1[63] = 8;   /* 33 bytes = 264 bits */
    sha256_compress(s256, b1);
    uint8_t h256[32];
    for (int i = 0; i < 8; i++) {
        h256[4*i] = (uint8_t)(s256[i] >> 24); h256[4*i+1] = (uint8_t)(s256[i] >> 16);
        h256[4*i+2] = (uint8_t)(s256[i] >> 8); h256[4*i+3] = (uint8_t)s256[i];
    }
    uint32_t s160[5] = { 0x67452301,0xefcdab89,0x98badcfe,0x10325476,0xc3d2e1f0 };
    for (int i = 0; i < 64; i++) b2[i] = 0;
    for (int i = 0; i < 32; i++) b2[i] = h256[i];
    b2[32] = 0x80;
    for (int i = 0; i < 8; i++) b2[56 + i] = 0;      /* little-endian length */
    b2[56] = 0x00; b2[57] = 0x01;                    /* 32 bytes = 256 bits */
    ripemd160_compress(s160, b2);
    for (int i = 0; i < 5; i++) {
        out20[4*i] = (uint8_t)s160[i];
        if (4*i+1 < 20) out20[4*i+1] = (uint8_t)(s160[i] >> 8);
        if (4*i+2 < 20) out20[4*i+2] = (uint8_t)(s160[i] >> 16);
        if (4*i+3 < 20) out20[4*i+3] = (uint8_t)(s160[i] >> 24);
    }
}

/* ============================================================ RNG (xoshiro256**) */
typedef struct { uint64_t s[4]; } rng_t;
__device__ __forceinline__ uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
__device__ __forceinline__ void rng_seed(rng_t *r, uint64_t a, uint64_t b) {
    uint64_t x = a ^ (b * 0xD1B54A32D192ED03ULL);
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&x);
}
__device__ __forceinline__ uint64_t rng_next(rng_t *r) {
    uint64_t result = r->s[1] * 5;
    result = ((result << 7) | (result >> 57)) * 9;
    uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0]; r->s[3] ^= r->s[1]; r->s[1] ^= r->s[2]; r->s[0] ^= r->s[3];
    r->s[2] ^= t; r->s[3] = (r->s[3] << 45) | (r->s[3] >> 19);
    return result;
}

/* build the phrase for candidate idx */
__device__ __forceinline__ int build_phrase(uint64_t master, unsigned long long idx, uint8_t phrase[128]) {
    rng_t rng;
    rng_seed(&rng, master, idx);
    int plen = 0;
    uint32_t used[12];
    for (int w = 0; w < 12; w++) {
        uint32_t wi = (uint32_t)(rng_next(&rng) & 0x7FF);
        if (g_distinct) {
            /* keep drawing until this word is not already in the phrase */
            int dup;
            do {
                dup = 0;
                for (int j = 0; j < w; j++) if (used[j] == wi) { dup = 1; break; }
                if (dup) wi = (uint32_t)(rng_next(&rng) & 0x7FF);
            } while (dup);
        }
        used[w] = wi;
        if (w) phrase[plen++] = ' ';
        uint8_t L = g_wlen[wi];
        for (int c = 0; c < L; c++) phrase[plen++] = (uint8_t)g_word[wi][c];
    }
    return plen;
}

/* Electrum version check: HMAC-SHA512("Seed version", phrase) starts with 01 or 100 */
/* which wallet type the phrase's version tag says it came from:
 *   0 = not an Electrum seed, 1 = standard "01", 2 = segwit "100", 3 = 2fa "101", 4 = 2fa_segwit "102" */
__device__ __forceinline__ int seed_type_of(const uint8_t *d) {
    if (d[0] == 0x01) return 1;
    if (d[0] == 0x10) return 2 + ((d[1] >> 4) & 3);   /* 0x100 -> 2, 0x101 -> 3, 0x102 -> 4 */
    return 0;
}

__device__ __noinline__ int electrum_valid(const uint8_t *phrase, int plen) {
    uint64_t is[8], os[8];
    hmac512_key_states((const uint8_t *)"Seed version", 12, is, os);
    uint8_t d[64];
    hmac512_states(is, os, phrase, plen, d);
    int t = seed_type_of(d);
    int want = g_seedtype;
    if (want == 0) return (t == 1) | (t == 2);        /* any standard or segwit seed */
    return t == want;
}

/* ================================================================ search kernels */
__device__ void record_hit(const uint8_t *phrase, int plen) {
    if (atomicCAS(&g_found, 0ULL, 1ULL) == 0ULL) {
        for (int i = 0; i < plen && i < 255; i++) g_found_phrase[i] = (char)phrase[i];
        g_found_phrase[plen < 255 ? plen : 255] = 0;
    }
}

/* phase 1: cheap version-prefix screen, compact kernel with no PBKDF2 code in it */
__global__ void screen_kernel(uint64_t master, unsigned long long base, unsigned long long count,
                              unsigned long long *hits, unsigned int *n_hits, unsigned int cap) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    uint8_t phrase[128];
    for (unsigned long long k = gid; k < count; k += stride) {
        int plen = build_phrase(master, base + k, phrase);
        if (electrum_valid(phrase, plen)) {
            unsigned int slot = atomicAdd(n_hits, 1u);
            if (slot < cap) hits[slot] = base + k;
        }
    }
}

/* phase 2: full derivation for the phrases phase 1 accepted */
__global__ void derive_kernel(uint64_t master, const unsigned long long *hits, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint8_t phrase[128];
    int plen = build_phrase(master, hits[i], phrase);
    uint8_t h[20];
    phrase_hash160(phrase, plen, h);
    int match = 1;
    for (int k = 0; k < 20; k++) if (h[k] != g_target[k]) { match = 0; break; }
    if (match) record_hit(phrase, plen);
}

/* single-phase mode: derive every phrase (no screen) */
__global__ void derive_all_kernel(uint64_t master, unsigned long long base, unsigned long long count) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    uint8_t phrase[128];
    for (unsigned long long k = gid; k < count; k += stride) {
        int plen = build_phrase(master, base + k, phrase);
        uint8_t h[20];
        phrase_hash160(phrase, plen, h);
        int match = 1;
        for (int j = 0; j < 20; j++) if (h[j] != g_target[j]) { match = 0; break; }
        if (match) record_hit(phrase, plen);
    }
}

/* run one phrase through the whole pipeline, print it */
__global__ void one_phrase_kernel(const uint8_t *phrase, int plen, uint8_t *out20, int *valid) {
    uint64_t is[8], os[8];
    hmac512_key_states((const uint8_t *)"Seed version", 12, is, os);
    uint8_t d[64];
    hmac512_states(is, os, phrase, plen, d);
    *valid = seed_type_of(d);                        /* 0 = not an Electrum seed */
    phrase_hash160(phrase, plen, out20);
}

__device__ void put_be(uint8_t *o, uint32_t w) {
    o[0] = (uint8_t)(w >> 24); o[1] = (uint8_t)(w >> 16); o[2] = (uint8_t)(w >> 8); o[3] = (uint8_t)w;
}

__global__ void hash_tests(uint8_t *out) {
    uint8_t blk[128];
    /* sha512("abc") */
    for (int i = 0; i < 128; i++) blk[i] = 0;
    blk[0] = 'a'; blk[1] = 'b'; blk[2] = 'c'; blk[3] = 0x80; blk[126] = 0; blk[127] = 24;
    uint64_t st[8];
    for (int i = 0; i < 8; i++) st[i] = IV512[i];
    sha512_compress(st, blk);
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) out[i*8 + j] = (uint8_t)(st[i] >> (56 - 8*j));
    }
    /* sha256("abc") */
    for (int i = 0; i < 64; i++) blk[i] = 0;
    blk[0] = 'a'; blk[1] = 'b'; blk[2] = 'c'; blk[3] = 0x80; blk[63] = 24;
    uint32_t s256[8] = { 0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19 };
    sha256_compress(s256, blk);
    for (int i = 0; i < 8; i++) put_be(out + 64 + 4*i, s256[i]);
    /* ripemd160("abc") */
    for (int i = 0; i < 64; i++) blk[i] = 0;
    blk[0] = 'a'; blk[1] = 'b'; blk[2] = 'c'; blk[3] = 0x80; blk[56] = 24;
    uint32_t s160[5] = { 0x67452301,0xefcdab89,0x98badcfe,0x10325476,0xc3d2e1f0 };
    ripemd160_compress(s160, blk);
    for (int i = 0; i < 5; i++) {
        out[96 + 4*i] = (uint8_t)s160[i];
        out[97 + 4*i] = (uint8_t)(s160[i] >> 8);
        out[98 + 4*i] = (uint8_t)(s160[i] >> 16);
        out[99 + 4*i] = (uint8_t)(s160[i] >> 24);
    }
    /* pubkey(1), pubkey(2) */
    uint8_t k[32], pub[33];
    for (int i = 0; i < 32; i++) k[i] = 0;
    k[31] = 1;
    pubkey33(k, pub);
    for (int i = 0; i < 33; i++) out[116 + i] = pub[i];
    k[31] = 2;
    pubkey33(k, pub);
    for (int i = 0; i < 33; i++) out[149 + i] = pub[i];
    /* electrum seed -> address hash160 for a known phrase */
    const char *ph = "legal winner thank year wave sausage worth useful legal winner thank yellow";
    uint8_t h160[20];
    phrase_hash160((const uint8_t *)ph, 75, h160);
    for (int i = 0; i < 20; i++) out[182 + i] = h160[i];
}

/* ====================================================================== host */
typedef struct {
    uint64_t magic, master, next_index, attempts;
} state_t;
#define STATE_MAGIC 0x47505531ULL
static const char *STATE_PATH = "seedhuntgpu.state";

static const char *TYPE_NAMES[] = { "standard+segwit", "standard", "segwit", "2fa", "2fa_segwit" };

/* fraction of random phrases whose version tag matches the requested wallet type */
static double accept_frac(int t) {
    return t == 0 ? 17.0 / 4096.0 : (t == 1 ? 1.0 / 256.0 : 1.0 / 4096.0);
}

/* phrases this build can produce: 2048^12, or 2048*2047*...*2037 when the words must differ */
static double SPACE;
static double space_phrases(int distinct) {
    double n = 1.0;
    for (int i = 0; i < 12; i++) n *= distinct ? (2048.0 - i) : 2048.0;
    return n;
}

static uint8_t TARGET[20] = { 0x2e,0x1d,0xa5,0x45,0x28,0x61,0x8d,0x64,0x12,0x75,
                              0xc1,0x14,0x80,0x72,0x4b,0xc3,0xc5,0xe6,0xb1,0x4e };
static uint64_t MASTER, NEXT_INDEX, ATTEMPTS;
static volatile sig_atomic_t STOP = 0;
static void on_sigint(int s) { (void)s; STOP = 1; }

/* plain-decimal percent with two significant digits, e.g. 0.00000000036 */
static void fmt_pct(double pct, char *out, size_t n) {
    if (!(pct > 0)) { snprintf(out, n, "0"); return; }
    int decimals = 0; double v = pct;
    while (v < 1.0 && decimals < 40) { v *= 10.0; decimals++; }
    snprintf(out, n, "%.*f", decimals + 1, pct);
}

static void fmt_elapsed(double sec, char *out, size_t n) {
    long long t = (long long)sec;
    snprintf(out, n, "%lld:%02lld:%02lld", t / 3600, (t / 60) % 60, t % 60);
}

static int term_width(void) {
#ifdef _WIN32
    CONSOLE_SCREEN_BUFFER_INFO csbi;
    if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &csbi)) {
        int w = csbi.srWindow.Right - csbi.srWindow.Left + 1;
        if (w > 0) return w;
    }
    return 80;
#else
    struct winsize w;
    if (ioctl(1, TIOCGWINSZ, &w) == 0 && w.ws_col > 0) return w.ws_col;
    return 80;
#endif
}

/* overwrite the previous status line in place */
static void status_line(const char *text) {
    size_t w = (size_t)term_width();
    printf("\r%s", text);
    size_t n = strlen(text);
    for (size_t i = n; i + 1 < w; i++) putchar(' ');
    fflush(stdout);
}

static double now_sec(void) {
#ifdef _WIN32
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
#endif
}

static int state_load(void) {
    FILE *f = fopen(STATE_PATH, "rb");
    if (!f) return 0;
    state_t s;
    size_t got = fread(&s, sizeof s, 1, f);
    fclose(f);
    if (got != 1 || s.magic != STATE_MAGIC) return 0;
    MASTER = s.master; NEXT_INDEX = s.next_index; ATTEMPTS = s.attempts;
    return 1;
}
static void state_save(void) {
    state_t s = { STATE_MAGIC, MASTER, NEXT_INDEX, ATTEMPTS };
    FILE *f = fopen(STATE_PATH, "wb");
    if (!f) return;
    fwrite(&s, sizeof s, 1, f);
    fclose(f);
}

static int load_words(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 0; }
    static char store[NWORDS][12];
    static uint8_t lens[NWORDS];
    int n = 0;
    char line[64];
    while (n < NWORDS && fgets(line, sizeof line, f)) {
        size_t L = strlen(line);
        while (L && (line[L-1] == '\n' || line[L-1] == '\r' || line[L-1] == ' ')) line[--L] = 0;
        if (!L) continue;
        if (L > 11) L = 11;
        memcpy(store[n], line, L);
        store[n][L] = 0;
        lens[n] = (uint8_t)L;
        n++;
    }
    fclose(f);
    if (n != NWORDS) { fprintf(stderr, "%s has %d words, expected %d\n", path, n, NWORDS); return 0; }
    ck(cudaMemcpyToSymbol(g_word, store, sizeof store), "words");
    ck(cudaMemcpyToSymbol(g_wlen, lens, sizeof lens), "lens");
    return 1;
}

static void hexstr(const uint8_t *b, int n, char *out) {
    static const char *h = "0123456789abcdef";
    for (int i = 0; i < n; i++) { out[2*i] = h[b[i] >> 4]; out[2*i+1] = h[b[i] & 15]; }
    out[2*n] = 0;
}

int main(int argc, char **argv) {
    const char *verify = NULL, *target_hex = NULL, *wordlist = "english.txt";
    unsigned long long chunk = 1ULL << 21;
    int reset = 0, selftest = 0, use_filter = 1, distinct = 1, seedtype = 0;
    unsigned long long fixed_master = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--verify") && i + 1 < argc) verify = argv[++i];
        else if (!strcmp(argv[i], "--selftest")) selftest = 1;
        else if (!strcmp(argv[i], "--reset")) reset = 1;
        else if (!strcmp(argv[i], "--no-filter")) use_filter = 0;
        else if (!strcmp(argv[i], "--target") && i + 1 < argc) target_hex = argv[++i];
        else if (!strcmp(argv[i], "--repeat")) distinct = 0;
        else if (!strcmp(argv[i], "--distinct")) distinct = 1;
        else if (!strcmp(argv[i], "--type") && i + 1 < argc) {
            const char *t = argv[++i];
            if (!strcmp(t, "any")) seedtype = 0;
            else if (!strcmp(t, "standard")) seedtype = 1;
            else if (!strcmp(t, "segwit")) seedtype = 2;
            else if (!strcmp(t, "2fa")) seedtype = 3;
            else if (!strcmp(t, "2fa_segwit")) seedtype = 4;
            else { fprintf(stderr, "--type takes any|standard|segwit|2fa|2fa_segwit\n"); return 1; }
        }
        else if (!strcmp(argv[i], "--wordlist") && i + 1 < argc) wordlist = argv[++i];
        else if (!strcmp(argv[i], "--chunk") && i + 1 < argc) chunk = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--master") && i + 1 < argc) fixed_master = strtoull(argv[++i], NULL, 10);
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 1; }
    }
    if (target_hex) {
        if (strlen(target_hex) != 40) { fprintf(stderr, "--target needs 40 hex chars\n"); return 1; }
        for (int i = 0; i < 20; i++) { unsigned v; sscanf(target_hex + 2*i, "%2x", &v); TARGET[i] = (uint8_t)v; }
    }

    int dev = 0; cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, dev), "props");
    if (!selftest && !verify) {
        printf("seedhunt-gpu - random Electrum 12-word search on the GPU\n");
        printf("device   : %s (%d SMs, compute %d.%d)\n", prop.name, prop.multiProcessorCount,
               prop.major, prop.minor);
    }
    if (!load_words(wordlist)) return 1;
    ck(cudaMemcpyToSymbol(g_target, TARGET, 20), "target");
    ck(cudaMemcpyToSymbol(g_distinct, &distinct, sizeof distinct), "distinct");
    ck(cudaMemcpyToSymbol(g_seedtype, &seedtype, sizeof seedtype), "seedtype");
    SPACE = space_phrases(distinct);

    setup_table<<<1, 1>>>();
    ck(cudaDeviceSynchronize(), "setup_table");

    if (selftest) {
        uint8_t *d, h[202];
        ck(cudaMalloc(&d, sizeof h), "malloc");
        hash_tests<<<1, 1>>>(d);
        ck(cudaDeviceSynchronize(), "hash_tests");
        ck(cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost), "copy");
        char s[200];
        hexstr(h, 64, s);      printf("sha512(abc)      %s\n", s);
        printf("  expect          ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f\n");
        hexstr(h + 64, 32, s); printf("sha256(abc)      %s\n", s);
        printf("  expect          ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\n");
        hexstr(h + 96, 20, s); printf("ripemd160(abc)   %s\n", s);
        printf("  expect          8eb208f7e05d987a9b044a8e98c6b087f15a0bfc\n");
        hexstr(h + 116, 33, s); printf("pubkey(1)        %s\n", s);
        printf("  expect          0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798\n");
        hexstr(h + 149, 33, s); printf("pubkey(2)        %s\n", s);
        printf("  expect          02c6047f9441ed7d6d3045406e95c07cd85c778e4b8cef3ca7abac09b95c709ee5\n");
        hexstr(h + 182, 20, s); printf("phrase hash160   %s\n", s);
        printf("  expect          30328d691ec6df8374764d9188fc952508a0df90\n");
        cudaFree(d);
        return 0;
    }

    if (verify) {
        uint8_t *dp; uint8_t *dout; int *dv;
        ck(cudaMalloc(&dp, 128), "p"); ck(cudaMalloc(&dout, 20), "o"); ck(cudaMalloc(&dv, 4), "v");
        ck(cudaMemcpy(dp, verify, strlen(verify) + 1, cudaMemcpyHostToDevice), "cp");
        one_phrase_kernel<<<1, 1>>>(dp, (int)strlen(verify), dout, dv);
        ck(cudaDeviceSynchronize(), "verify");
        uint8_t h[20]; int valid = 0;
        ck(cudaMemcpy(h, dout, 20, cudaMemcpyDeviceToHost), "ch");
        ck(cudaMemcpy(&valid, dv, 4, cudaMemcpyDeviceToHost), "cv");
        char s[64]; hexstr(h, 20, s);
        printf("phrase : %s\n", verify);
        printf("type   : %s\n", valid ? TYPE_NAMES[valid] : "not an Electrum seed");
        printf("hash160: %s\n", s);
        printf("match  : %s\n", memcmp(h, TARGET, 20) == 0 ? "YES" : "no");
        return 0;
    }

    if (reset) remove(STATE_PATH);
    if (!state_load()) { MASTER = 0; NEXT_INDEX = 0; ATTEMPTS = 0; }
    if (fixed_master) { MASTER = fixed_master; if (reset) { NEXT_INDEX = 0; ATTEMPTS = 0; } }
    if (!MASTER) {
        uint64_t t = (uint64_t)(now_sec() * 1e9) ^ (uint64_t)time(NULL);
        FILE *u = fopen("/dev/urandom", "rb");
        if (u) { uint64_t r; if (fread(&r, sizeof r, 1, u) == 1) t ^= r; fclose(u); }
        MASTER = t ? t : 0x9E3779B97F4A7C15ULL;
        NEXT_INDEX = 0; ATTEMPTS = 0;
    }
    signal(SIGINT, on_sigint);
    signal(SIGTERM, on_sigint);

    {
        char th[64];
        hexstr(TARGET, 20, th);
        printf("target   : %s%s\n", th,
               target_hex ? "" : "  (bc1q9cw623fgvxxkgyn4cy2gqujtc0z7dv2w2v8qq3)");
    }
    printf("state    : %s (resuming at %llu guesses)\n", STATE_PATH, (unsigned long long)ATTEMPTS);
    printf("space    : %.4g phrases (%s), %.2g reachable seeds after the %s check (1 phrase in %.0f)\n",
           SPACE, distinct ? "no repeated words" : "words may repeat",
           SPACE * accept_frac(seedtype), TYPE_NAMES[seedtype], 1.0 / accept_frac(seedtype));
    printf("Ctrl-C to stop; run the same command to resume.\n\n");

    double t0 = now_sec();
    unsigned long long a_start = ATTEMPTS;
    cudaStream_t ps;
    ck(cudaStreamCreate(&ps), "stream");

    unsigned int cap = (unsigned int)(chunk / 120 + 4096);
    unsigned long long *d_hits = NULL;
    unsigned int *d_nhits = NULL;
    ck(cudaMalloc(&d_hits, cap * sizeof(unsigned long long)), "hits");
    ck(cudaMalloc(&d_nhits, sizeof(unsigned int)), "nhits");
    int threads = 256;
    int blocks = prop.multiProcessorCount * 32;

    while (!STOP) {
        unsigned long long found = 0;
        if (use_filter) {
            ck(cudaMemsetAsync(d_nhits, 0, sizeof(unsigned int), 0), "nhits");
            screen_kernel<<<blocks, threads>>>(MASTER, NEXT_INDEX, chunk, d_hits, d_nhits, cap);
            ck(cudaDeviceSynchronize(), "screen");
            unsigned int n = 0;
            ck(cudaMemcpy(&n, d_nhits, sizeof n, cudaMemcpyDeviceToHost), "n");
            if (n > cap) n = cap;
            if (n > 0) {
                derive_kernel<<<(n + threads - 1) / threads, threads>>>(MASTER, d_hits, n);
                ck(cudaDeviceSynchronize(), "derive");
            }
        } else {
            derive_all_kernel<<<blocks, threads>>>(MASTER, NEXT_INDEX, chunk);
            ck(cudaDeviceSynchronize(), "derive all");
        }
        NEXT_INDEX += chunk;
        ATTEMPTS += chunk;
        {
            double el = now_sec() - t0;
            double rate = el > 0 ? (double)(ATTEMPTS - a_start) / el : 0.0;
            double pct = (double)ATTEMPTS / (SPACE / 100.0);   /* percent of the reachable space */
            char ps[64], es[32], full[256], mid[256], small[256], tiny[80];
            fmt_pct(pct, ps, sizeof ps);
            fmt_elapsed(el, es, sizeof es);
            double inv = pct > 0 ? 100.0 / pct : 0.0;
            snprintf(full,  sizeof full,  "%llu guesses | %.0f phrases/s | %s%% checked | 1 in %.1e | run %s",
                     (unsigned long long)ATTEMPTS, rate, ps, inv, es);
            snprintf(mid,   sizeof mid,   "%.0f/s | %s%% checked | 1 in %.1e | %s", rate, ps, inv, es);
            snprintf(small, sizeof small, "%s%% checked | 1 in %.1e | %s", ps, inv, es);
            snprintf(tiny,  sizeof tiny,  "%s%%", ps);
            size_t w = (size_t)term_width() - 1;
            status_line(strlen(full) <= w ? full : strlen(mid) <= w ? mid
                      : strlen(small) <= w ? small : tiny);
        }
        state_save();
        ck(cudaMemcpyFromSymbol(&found, g_found, sizeof found), "found");
        if (found) {
            char ph[256] = {0};
            ck(cudaMemcpyFromSymbol(ph, g_found_phrase, sizeof ph), "phrase");
            printf("\n\n*** FOUND ***\n%s\n", ph);
            printf("Restore those 12 words in Electrum and send the bitcoin out.\n");
            return 0;
        }
    }
    double el = now_sec() - t0;
    {
        char ps[64];
        double pct = (double)ATTEMPTS / (SPACE / 100.0);
        fmt_pct(pct, ps, sizeof ps);
        printf("\nspace checked: %s%%  (1 in %.1e)  |  %llu of %.3g phrases\n",
               ps, pct > 0 ? 100.0 / pct : 0.0, (unsigned long long)ATTEMPTS, SPACE);
    }
    printf("\nstopped after %.0f s, %llu guesses this run (%.0f/s), %llu total\n",
           el, (unsigned long long)(ATTEMPTS - a_start),
           el > 0 ? (double)(ATTEMPTS - a_start) / el : 0.0, (unsigned long long)ATTEMPTS);
    printf("no match yet; state saved, restart the same command to continue.\n");
    return 0;
}