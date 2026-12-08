// Solana vanity address search kernel (CUDA C++, compiled with NVRTC).
//
// Per candidate key:
//   counter --SHA-256(base || counter)--> 32-byte seed --SHA-512, clamp--> scalar a
//   A = a*B on ed25519 using a fixed-base window table (one mixed addition per window, no doublings)
//   Montgomery batch inversion across BATCH keys per thread -> affine (x, y)
//   compress -> base58 digits -> per-position bitmask match against the requested prefix/suffix
//
// The host re-derives every reported key with a reference ed25519 implementation before showing it.

typedef unsigned char u8;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;
typedef long long i64;

#ifndef WBITS
#define WBITS 14            // window width of the fixed-base table
#endif
#ifndef BATCH
#define BATCH 32            // keys per batched inversion
#endif
#define NWIN ((255 + WBITS - 1) / WBITS)
#define WSIZE (1u << WBITS)
#define ENTRY 30            // i32 per table entry: three field elements

// params[] layout (u64 words) - keep in sync with gpu_engine.py
#define P_BASE 0            // 8 words: SHA-256 message words 0..7 (random per launch)
#define P_PLEN 8
#define P_SLEN 9
#define P_MAXRES 10
#define P_PMASK 16          // 44 words: allowed-digit bitmask per prefix position
#define P_SMASK 64          // 44 words: allowed-digit bitmask per suffix position (from the end)

#define INL __device__ __forceinline__

// ------------------------------------------------------------------ SHA-2

static const u32 IV256[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au, 0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};
static const u32 K256[64] = {
    0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u, 0x3956C25Bu, 0x59F111F1u, 0x923F82A4u, 0xAB1C5ED5u,
    0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u, 0x72BE5D74u, 0x80DEB1FEu, 0x9BDC06A7u, 0xC19BF174u,
    0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu, 0x2DE92C6Fu, 0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu,
    0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u, 0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u,
    0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u, 0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
    0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u, 0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u,
    0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u, 0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
    0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u, 0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u,
};
static const u64 IV512[8] = {
    0x6A09E667F3BCC908ULL, 0xBB67AE8584CAA73BULL, 0x3C6EF372FE94F82BULL, 0xA54FF53A5F1D36F1ULL,
    0x510E527FADE682D1ULL, 0x9B05688C2B3E6C1FULL, 0x1F83D9ABFB41BD6BULL, 0x5BE0CD19137E2179ULL,
};
static const u64 K512[80] = {
    0x428A2F98D728AE22ULL, 0x7137449123EF65CDULL, 0xB5C0FBCFEC4D3B2FULL, 0xE9B5DBA58189DBBCULL,
    0x3956C25BF348B538ULL, 0x59F111F1B605D019ULL, 0x923F82A4AF194F9BULL, 0xAB1C5ED5DA6D8118ULL,
    0xD807AA98A3030242ULL, 0x12835B0145706FBEULL, 0x243185BE4EE4B28CULL, 0x550C7DC3D5FFB4E2ULL,
    0x72BE5D74F27B896FULL, 0x80DEB1FE3B1696B1ULL, 0x9BDC06A725C71235ULL, 0xC19BF174CF692694ULL,
    0xE49B69C19EF14AD2ULL, 0xEFBE4786384F25E3ULL, 0x0FC19DC68B8CD5B5ULL, 0x240CA1CC77AC9C65ULL,
    0x2DE92C6F592B0275ULL, 0x4A7484AA6EA6E483ULL, 0x5CB0A9DCBD41FBD4ULL, 0x76F988DA831153B5ULL,
    0x983E5152EE66DFABULL, 0xA831C66D2DB43210ULL, 0xB00327C898FB213FULL, 0xBF597FC7BEEF0EE4ULL,
    0xC6E00BF33DA88FC2ULL, 0xD5A79147930AA725ULL, 0x06CA6351E003826FULL, 0x142929670A0E6E70ULL,
    0x27B70A8546D22FFCULL, 0x2E1B21385C26C926ULL, 0x4D2C6DFC5AC42AEDULL, 0x53380D139D95B3DFULL,
    0x650A73548BAF63DEULL, 0x766A0ABB3C77B2A8ULL, 0x81C2C92E47EDAEE6ULL, 0x92722C851482353BULL,
    0xA2BFE8A14CF10364ULL, 0xA81A664BBC423001ULL, 0xC24B8B70D0F89791ULL, 0xC76C51A30654BE30ULL,
    0xD192E819D6EF5218ULL, 0xD69906245565A910ULL, 0xF40E35855771202AULL, 0x106AA07032BBD1B8ULL,
    0x19A4C116B8D2D0C8ULL, 0x1E376C085141AB53ULL, 0x2748774CDF8EEB99ULL, 0x34B0BCB5E19B48A8ULL,
    0x391C0CB3C5C95A63ULL, 0x4ED8AA4AE3418ACBULL, 0x5B9CCA4F7763E373ULL, 0x682E6FF3D6B2B8A3ULL,
    0x748F82EE5DEFB2FCULL, 0x78A5636F43172F60ULL, 0x84C87814A1F0AB72ULL, 0x8CC702081A6439ECULL,
    0x90BEFFFA23631E28ULL, 0xA4506CEBDE82BDE9ULL, 0xBEF9A3F7B2C67915ULL, 0xC67178F2E372532BULL,
    0xCA273ECEEA26619CULL, 0xD186B8C721C0C207ULL, 0xEADA7DD6CDE0EB1EULL, 0xF57D4F7FEE6ED178ULL,
    0x06F067AA72176FBAULL, 0x0A637DC5A2C898A6ULL, 0x113F9804BEF90DAEULL, 0x1B710B35131C471BULL,
    0x28DB77F523047D84ULL, 0x32CAAB7B40C72493ULL, 0x3C9EBE0A15C9BEBCULL, 0x431D67C49C100D4CULL,
    0x4CC5D4BECB3E42B6ULL, 0x597F299CFC657E2AULL, 0x5FCB6FAB3AD6FAECULL, 0x6C44198C4A475817ULL,
};

#define ROR32(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
#define ROR64(x, n) (((x) >> (n)) | ((x) << (64 - (n))))

// seed = SHA-256(base[32 bytes] || counter[8 bytes, big-endian]); returned as 8 big-endian words
INL void sha256_seed(u32 s[8], const u32 base[8], u64 counter) {
    u32 w[16];
    for (int i = 0; i < 8; i++) w[i] = base[i];
    w[8] = (u32)(counter >> 32);
    w[9] = (u32)counter;
    w[10] = 0x80000000u;
    w[11] = 0; w[12] = 0; w[13] = 0; w[14] = 0;
    w[15] = 320;
    u32 a = IV256[0], b = IV256[1], c = IV256[2], d = IV256[3];
    u32 e = IV256[4], f = IV256[5], g = IV256[6], h = IV256[7];
#pragma unroll
    for (int i = 0; i < 64; i++) {
        if (i >= 16) {
            u32 x = w[(i + 1) & 15], y = w[(i + 14) & 15];
            w[i & 15] += (ROR32(x, 7) ^ ROR32(x, 18) ^ (x >> 3)) + w[(i + 9) & 15]
                       + (ROR32(y, 17) ^ ROR32(y, 19) ^ (y >> 10));
        }
        u32 t1 = h + (ROR32(e, 6) ^ ROR32(e, 11) ^ ROR32(e, 25)) + ((e & f) ^ (~e & g)) + K256[i] + w[i & 15];
        u32 t2 = (ROR32(a, 2) ^ ROR32(a, 13) ^ ROR32(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    s[0] = IV256[0] + a; s[1] = IV256[1] + b; s[2] = IV256[2] + c; s[3] = IV256[3] + d;
    s[4] = IV256[4] + e; s[5] = IV256[5] + f; s[6] = IV256[6] + g; s[7] = IV256[7] + h;
}

INL u64 bswap64(u64 x) {
    x = ((x & 0x00FF00FF00FF00FFULL) << 8) | ((x >> 8) & 0x00FF00FF00FF00FFULL);
    x = ((x & 0x0000FFFF0000FFFFULL) << 16) | ((x >> 16) & 0x0000FFFF0000FFFFULL);
    return (x << 32) | (x >> 32);
}

INL u32 bswap32(u32 x) {
    x = ((x & 0x00FF00FFu) << 8) | ((x >> 8) & 0x00FF00FFu);
    return (x << 16) | (x >> 16);
}

// ed25519 secret scalar: first half of SHA-512(seed), clamped, as 4 little-endian 64-bit words
INL void sha512_scalar(u64 sc[4], const u32 s[8]) {
    u64 w[16];
    for (int i = 0; i < 4; i++) w[i] = ((u64)s[2 * i] << 32) | s[2 * i + 1];
    w[4] = 0x8000000000000000ULL;
    for (int i = 5; i < 15; i++) w[i] = 0;
    w[15] = 256;
    u64 a = IV512[0], b = IV512[1], c = IV512[2], d = IV512[3];
    u64 e = IV512[4], f = IV512[5], g = IV512[6], h = IV512[7];
#pragma unroll
    for (int i = 0; i < 80; i++) {
        if (i >= 16) {
            u64 x = w[(i + 1) & 15], y = w[(i + 14) & 15];
            w[i & 15] += (ROR64(x, 1) ^ ROR64(x, 8) ^ (x >> 7)) + w[(i + 9) & 15]
                       + (ROR64(y, 19) ^ ROR64(y, 61) ^ (y >> 6));
        }
        u64 t1 = h + (ROR64(e, 14) ^ ROR64(e, 18) ^ ROR64(e, 41)) + ((e & f) ^ (~e & g)) + K512[i] + w[i & 15];
        u64 t2 = (ROR64(a, 28) ^ ROR64(a, 34) ^ ROR64(a, 39)) + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    sc[0] = bswap64(IV512[0] + a) & ~7ULL;
    sc[1] = bswap64(IV512[1] + b);
    sc[2] = bswap64(IV512[2] + c);
    sc[3] = (bswap64(IV512[3] + d) & 0x7FFFFFFFFFFFFFFFULL) | 0x4000000000000000ULL;
}

// ------------------------------------------------------------------ field arithmetic mod 2^255-19
// Ten signed limbs in radix 2^25.5 (the "ref10" representation).

struct fe { i32 v[10]; };

// 32x32->64 signed product (a single mul.wide on the GPU)
INL i64 M(i32 a, i32 b) {
    i64 r;
    asm("mul.wide.s32 %0, %1, %2;" : "=l"(r) : "r"(a), "r"(b));
    return r;
}
// Small constant times limb, done with wrapping unsigned math so the compiler keeps it 32-bit
// instead of widening it into a full 64-bit multiply.
#define W32(k, x) ((i32)((k) * (u32)(x)))

INL void fe_add(fe &h, const fe &f, const fe &g) {
    for (int i = 0; i < 10; i++) h.v[i] = f.v[i] + g.v[i];
}

INL void fe_sub(fe &h, const fe &f, const fe &g) {
    for (int i = 0; i < 10; i++) h.v[i] = f.v[i] - g.v[i];
}

INL void fe_mul(fe &h, const fe &f, const fe &g) {
    const i32 f0 = f.v[0], g0 = g.v[0];
    const i32 f1 = f.v[1], g1 = g.v[1];
    const i32 f2 = f.v[2], g2 = g.v[2];
    const i32 f3 = f.v[3], g3 = g.v[3];
    const i32 f4 = f.v[4], g4 = g.v[4];
    const i32 f5 = f.v[5], g5 = g.v[5];
    const i32 f6 = f.v[6], g6 = g.v[6];
    const i32 f7 = f.v[7], g7 = g.v[7];
    const i32 f8 = f.v[8], g8 = g.v[8];
    const i32 f9 = f.v[9], g9 = g.v[9];
    const i32 g1_19 = W32(19u, g1);
    const i32 g2_19 = W32(19u, g2);
    const i32 g3_19 = W32(19u, g3);
    const i32 g4_19 = W32(19u, g4);
    const i32 g5_19 = W32(19u, g5);
    const i32 g6_19 = W32(19u, g6);
    const i32 g7_19 = W32(19u, g7);
    const i32 g8_19 = W32(19u, g8);
    const i32 g9_19 = W32(19u, g9);
    const i32 f1_2 = W32(2u, f1);
    const i32 f3_2 = W32(2u, f3);
    const i32 f5_2 = W32(2u, f5);
    const i32 f7_2 = W32(2u, f7);
    const i32 f9_2 = W32(2u, f9);
    i64 h0 = M(f0, g0) + M(f1_2, g9_19) + M(f2, g8_19) + M(f3_2, g7_19) + M(f4, g6_19) + M(f5_2, g5_19) + M(f6, g4_19) + M(f7_2, g3_19) + M(f8, g2_19) + M(f9_2, g1_19);
    i64 h1 = M(f0, g1) + M(f1, g0) + M(f2, g9_19) + M(f3, g8_19) + M(f4, g7_19) + M(f5, g6_19) + M(f6, g5_19) + M(f7, g4_19) + M(f8, g3_19) + M(f9, g2_19);
    i64 h2 = M(f0, g2) + M(f1_2, g1) + M(f2, g0) + M(f3_2, g9_19) + M(f4, g8_19) + M(f5_2, g7_19) + M(f6, g6_19) + M(f7_2, g5_19) + M(f8, g4_19) + M(f9_2, g3_19);
    i64 h3 = M(f0, g3) + M(f1, g2) + M(f2, g1) + M(f3, g0) + M(f4, g9_19) + M(f5, g8_19) + M(f6, g7_19) + M(f7, g6_19) + M(f8, g5_19) + M(f9, g4_19);
    i64 h4 = M(f0, g4) + M(f1_2, g3) + M(f2, g2) + M(f3_2, g1) + M(f4, g0) + M(f5_2, g9_19) + M(f6, g8_19) + M(f7_2, g7_19) + M(f8, g6_19) + M(f9_2, g5_19);
    i64 h5 = M(f0, g5) + M(f1, g4) + M(f2, g3) + M(f3, g2) + M(f4, g1) + M(f5, g0) + M(f6, g9_19) + M(f7, g8_19) + M(f8, g7_19) + M(f9, g6_19);
    i64 h6 = M(f0, g6) + M(f1_2, g5) + M(f2, g4) + M(f3_2, g3) + M(f4, g2) + M(f5_2, g1) + M(f6, g0) + M(f7_2, g9_19) + M(f8, g8_19) + M(f9_2, g7_19);
    i64 h7 = M(f0, g7) + M(f1, g6) + M(f2, g5) + M(f3, g4) + M(f4, g3) + M(f5, g2) + M(f6, g1) + M(f7, g0) + M(f8, g9_19) + M(f9, g8_19);
    i64 h8 = M(f0, g8) + M(f1_2, g7) + M(f2, g6) + M(f3_2, g5) + M(f4, g4) + M(f5_2, g3) + M(f6, g2) + M(f7_2, g1) + M(f8, g0) + M(f9_2, g9_19);
    i64 h9 = M(f0, g9) + M(f1, g8) + M(f2, g7) + M(f3, g6) + M(f4, g5) + M(f5, g4) + M(f6, g3) + M(f7, g2) + M(f8, g1) + M(f9, g0);
    i64 c;
    c = (h0 + (1LL << 25)) >> 26; h1 += c; h0 -= c << 26;
    c = (h4 + (1LL << 25)) >> 26; h5 += c; h4 -= c << 26;
    c = (h1 + (1LL << 24)) >> 25; h2 += c; h1 -= c << 25;
    c = (h5 + (1LL << 24)) >> 25; h6 += c; h5 -= c << 25;
    c = (h2 + (1LL << 25)) >> 26; h3 += c; h2 -= c << 26;
    c = (h6 + (1LL << 25)) >> 26; h7 += c; h6 -= c << 26;
    c = (h3 + (1LL << 24)) >> 25; h4 += c; h3 -= c << 25;
    c = (h7 + (1LL << 24)) >> 25; h8 += c; h7 -= c << 25;
    c = (h4 + (1LL << 25)) >> 26; h5 += c; h4 -= c << 26;
    c = (h8 + (1LL << 25)) >> 26; h9 += c; h8 -= c << 26;
    c = (h9 + (1LL << 24)) >> 25; h0 += c * 19; h9 -= c << 25;
    c = (h0 + (1LL << 25)) >> 26; h1 += c; h0 -= c << 26;
    h.v[0] = (i32)h0; h.v[1] = (i32)h1; h.v[2] = (i32)h2; h.v[3] = (i32)h3; h.v[4] = (i32)h4;
    h.v[5] = (i32)h5; h.v[6] = (i32)h6; h.v[7] = (i32)h7; h.v[8] = (i32)h8; h.v[9] = (i32)h9;
}

INL void fe_sq(fe &h, const fe &f) {
    const i32 f0 = f.v[0];
    const i32 f1 = f.v[1];
    const i32 f2 = f.v[2];
    const i32 f3 = f.v[3];
    const i32 f4 = f.v[4];
    const i32 f5 = f.v[5];
    const i32 f6 = f.v[6];
    const i32 f7 = f.v[7];
    const i32 f8 = f.v[8];
    const i32 f9 = f.v[9];
    i64 h0 = M(f0, f0) + M(W32(4u, f1), W32(19u, f9)) + M(W32(2u, f2), W32(19u, f8)) + M(W32(4u, f3), W32(19u, f7)) + M(W32(2u, f4), W32(19u, f6)) + M(W32(2u, f5), W32(19u, f5));
    i64 h1 = M(W32(2u, f0), f1) + M(W32(2u, f2), W32(19u, f9)) + M(W32(2u, f3), W32(19u, f8)) + M(W32(2u, f4), W32(19u, f7)) + M(W32(2u, f5), W32(19u, f6));
    i64 h2 = M(W32(2u, f0), f2) + M(W32(2u, f1), f1) + M(W32(4u, f3), W32(19u, f9)) + M(W32(2u, f4), W32(19u, f8)) + M(W32(4u, f5), W32(19u, f7)) + M(f6, W32(19u, f6));
    i64 h3 = M(W32(2u, f0), f3) + M(W32(2u, f1), f2) + M(W32(2u, f4), W32(19u, f9)) + M(W32(2u, f5), W32(19u, f8)) + M(W32(2u, f6), W32(19u, f7));
    i64 h4 = M(W32(2u, f0), f4) + M(W32(4u, f1), f3) + M(f2, f2) + M(W32(4u, f5), W32(19u, f9)) + M(W32(2u, f6), W32(19u, f8)) + M(W32(2u, f7), W32(19u, f7));
    i64 h5 = M(W32(2u, f0), f5) + M(W32(2u, f1), f4) + M(W32(2u, f2), f3) + M(W32(2u, f6), W32(19u, f9)) + M(W32(2u, f7), W32(19u, f8));
    i64 h6 = M(W32(2u, f0), f6) + M(W32(4u, f1), f5) + M(W32(2u, f2), f4) + M(W32(2u, f3), f3) + M(W32(4u, f7), W32(19u, f9)) + M(f8, W32(19u, f8));
    i64 h7 = M(W32(2u, f0), f7) + M(W32(2u, f1), f6) + M(W32(2u, f2), f5) + M(W32(2u, f3), f4) + M(W32(2u, f8), W32(19u, f9));
    i64 h8 = M(W32(2u, f0), f8) + M(W32(4u, f1), f7) + M(W32(2u, f2), f6) + M(W32(4u, f3), f5) + M(f4, f4) + M(W32(2u, f9), W32(19u, f9));
    i64 h9 = M(W32(2u, f0), f9) + M(W32(2u, f1), f8) + M(W32(2u, f2), f7) + M(W32(2u, f3), f6) + M(W32(2u, f4), f5);
    i64 c;
    c = (h0 + (1LL << 25)) >> 26; h1 += c; h0 -= c << 26;
    c = (h4 + (1LL << 25)) >> 26; h5 += c; h4 -= c << 26;
    c = (h1 + (1LL << 24)) >> 25; h2 += c; h1 -= c << 25;
    c = (h5 + (1LL << 24)) >> 25; h6 += c; h5 -= c << 25;
    c = (h2 + (1LL << 25)) >> 26; h3 += c; h2 -= c << 26;
    c = (h6 + (1LL << 25)) >> 26; h7 += c; h6 -= c << 26;
    c = (h3 + (1LL << 24)) >> 25; h4 += c; h3 -= c << 25;
    c = (h7 + (1LL << 24)) >> 25; h8 += c; h7 -= c << 25;
    c = (h4 + (1LL << 25)) >> 26; h5 += c; h4 -= c << 26;
    c = (h8 + (1LL << 25)) >> 26; h9 += c; h8 -= c << 26;
    c = (h9 + (1LL << 24)) >> 25; h0 += c * 19; h9 -= c << 25;
    c = (h0 + (1LL << 25)) >> 26; h1 += c; h0 -= c << 26;
    h.v[0] = (i32)h0; h.v[1] = (i32)h1; h.v[2] = (i32)h2; h.v[3] = (i32)h3; h.v[4] = (i32)h4;
    h.v[5] = (i32)h5; h.v[6] = (i32)h6; h.v[7] = (i32)h7; h.v[8] = (i32)h8; h.v[9] = (i32)h9;
}

INL void fe_sqn(fe &h, const fe &f, int n) {
    fe_sq(h, f);
    for (int i = 1; i < n; i++) fe_sq(h, h);
}

// out = z^(p-2)
__device__ __noinline__ void fe_invert(fe &out, const fe &z) {
    fe t0, t1, t2, t3;
    fe_sq(t0, z);                           // 2
    fe_sqn(t1, t0, 2);                      // 8
    fe_mul(t1, z, t1);                      // 9
    fe_mul(t0, t0, t1);                     // 11
    fe_sq(t2, t0);                          // 22
    fe_mul(t1, t1, t2);                     // 2^5 - 1
    fe_sqn(t2, t1, 5);  fe_mul(t1, t2, t1); // 2^10 - 1
    fe_sqn(t2, t1, 10); fe_mul(t2, t2, t1); // 2^20 - 1
    fe_sqn(t3, t2, 20); fe_mul(t2, t3, t2); // 2^40 - 1
    fe_sqn(t2, t2, 10); fe_mul(t1, t2, t1); // 2^50 - 1
    fe_sqn(t2, t1, 50); fe_mul(t2, t2, t1); // 2^100 - 1
    fe_sqn(t3, t2, 100); fe_mul(t2, t3, t2);// 2^200 - 1
    fe_sqn(t2, t2, 50); fe_mul(t1, t2, t1); // 2^250 - 1
    fe_sqn(t1, t1, 5);  fe_mul(out, t1, t0);// 2^255 - 21
}

// Fully reduce and pack into 4 little-endian 64-bit words (255 bits).
INL void fe_canon(u64 w[4], const fe &f) {
    i32 h0 = f.v[0], h1 = f.v[1], h2 = f.v[2], h3 = f.v[3], h4 = f.v[4];
    i32 h5 = f.v[5], h6 = f.v[6], h7 = f.v[7], h8 = f.v[8], h9 = f.v[9];
    i32 q = (19 * h9 + (1 << 24)) >> 25;
    q = (h0 + q) >> 26; q = (h1 + q) >> 25; q = (h2 + q) >> 26; q = (h3 + q) >> 25; q = (h4 + q) >> 26;
    q = (h5 + q) >> 25; q = (h6 + q) >> 26; q = (h7 + q) >> 25; q = (h8 + q) >> 26; q = (h9 + q) >> 25;
    h0 += 19 * q;
    i32 c;
    c = h0 >> 26; h1 += c; h0 -= c << 26;
    c = h1 >> 25; h2 += c; h1 -= c << 25;
    c = h2 >> 26; h3 += c; h2 -= c << 26;
    c = h3 >> 25; h4 += c; h3 -= c << 25;
    c = h4 >> 26; h5 += c; h4 -= c << 26;
    c = h5 >> 25; h6 += c; h5 -= c << 25;
    c = h6 >> 26; h7 += c; h6 -= c << 26;
    c = h7 >> 25; h8 += c; h7 -= c << 25;
    c = h8 >> 26; h9 += c; h8 -= c << 26;
    c = h9 >> 25; h9 -= c << 25;
    w[0] = (u64)(u32)h0 | ((u64)(u32)h1 << 26) | ((u64)(u32)h2 << 51);
    w[1] = ((u64)(u32)h2 >> 13) | ((u64)(u32)h3 << 13) | ((u64)(u32)h4 << 38);
    w[2] = (u64)(u32)h5 | ((u64)(u32)h6 << 25) | ((u64)(u32)h7 << 51);
    w[3] = ((u64)(u32)h7 >> 13) | ((u64)(u32)h8 << 12) | ((u64)(u32)h9 << 38);
}

// ------------------------------------------------------------------ ed25519 fixed-base multiplication

struct ge { fe X, Y, Z, T; };   // extended coordinates, x = X/Z, y = Y/Z, T = XY/Z

INL void fe_load(fe &r, const i32 *p) {
    for (int i = 0; i < 10; i++) r.v[i] = p[i];
}

// r += q, where q is an affine table point stored as (y+x, y-x, 2dxy). T is skipped on the last step.
INL void ge_madd(ge &r, const i32 *q, bool need_t) {
    fe ypx, ymx, xy2d, a, b, c, d, t;
    fe_load(ypx, q); fe_load(ymx, q + 10); fe_load(xy2d, q + 20);
    fe_add(t, r.Y, r.X); fe_mul(a, t, ypx);
    fe_sub(t, r.Y, r.X); fe_mul(b, t, ymx);
    fe_mul(c, xy2d, r.T);
    fe_add(d, r.Z, r.Z);
    fe ex, ey, ez, et;
    fe_sub(ex, a, b); fe_add(ey, a, b); fe_add(ez, d, c); fe_sub(et, d, c);
    fe_mul(r.X, ex, et);
    fe_mul(r.Y, ey, ez);
    fe_mul(r.Z, ez, et);
    if (need_t) fe_mul(r.T, ex, ey);
}

INL u32 scalar_window(const u64 sc[4], int i) {
    int bit = i * WBITS, w = bit >> 6, s = bit & 63;
    u64 v = sc[w] >> s;
    if (s + WBITS > 64 && w < 3) v |= sc[w + 1] << (64 - s);
    return (u32)v & (WSIZE - 1);
}

// Public key point (projective X:Y:Z) for the key derived from `counter`.
INL void derive_point(fe &X, fe &Y, fe &Z, const i32 *table, const u32 base[8], u64 counter) {
    u32 seed[8];
    u64 sc[4];
    sha256_seed(seed, base, counter);
    sha512_scalar(sc, seed);
    ge p;
    // window 0 is stored as (x, y, xy) so the accumulator starts without any arithmetic
    const i32 *e = table + (size_t)scalar_window(sc, 0) * ENTRY;
    fe_load(p.X, e); fe_load(p.Y, e + 10); fe_load(p.T, e + 20);
    for (int i = 0; i < 10; i++) p.Z.v[i] = 0;
    p.Z.v[0] = 1;
    for (int i = 1; i < NWIN; i++)
        ge_madd(p, table + ((size_t)i * WSIZE + scalar_window(sc, i)) * ENTRY, i != NWIN - 1);
    X = p.X; Y = p.Y; Z = p.Z;
}

// ------------------------------------------------------------------ base58 + pattern match

// pk = compressed public key as 4 little-endian words. Computes all base58 digits and tests them
// against the per-position digit bitmasks.
INL bool match(const u64 pk[4], const u64 *params) {
    u32 n[8];                                    // the key as a big-endian 256-bit integer
    for (int k = 0; k < 4; k++) {
        n[2 * k] = bswap32((u32)pk[k]);
        n[2 * k + 1] = bswap32((u32)(pk[k] >> 32));
    }
    int z = 0;                                   // leading zero bytes -> leading '1' characters
    {
        int k = 0;
        while (k < 8 && n[k] == 0) { z += 4; k++; }
        if (k < 8) z += __clz((int)n[k]) >> 3;
    }
    u8 d[45];                                    // digits, least significant first
    for (int pass = 0; pass < 9; pass++) {
        u64 r = 0;
        for (int k = (pass > 1 ? pass - 1 : 0); k < 8; k++) {
            u64 cur = (r << 32) | n[k];
            u64 q = cur / 656356768ULL;          // 58^5
            r = cur - q * 656356768ULL;
            n[k] = (u32)q;
        }
        u32 rr = (u32)r;
        for (int t = 0; t < 5; t++) { d[pass * 5 + t] = (u8)(rr % 58u); rr /= 58u; }
    }
    int nd = 45;
    while (nd > 0 && d[nd - 1] == 0) nd--;
    int len = z + nd;
    int plen = (int)params[P_PLEN], slen = (int)params[P_SLEN];
    if (len < plen || len < slen) return false;
    u64 ok = 1;
    for (int i = 0; i < plen; i++) {
        u32 c = (i < z) ? 0u : d[nd - 1 - (i - z)];
        ok &= params[P_PMASK + i] >> c;
    }
    for (int e = 0; e < slen; e++) {
        u32 c = (e < nd) ? d[e] : 0u;
        ok &= params[P_SMASK + e] >> c;
    }
    return (ok & 1) != 0;
}

INL void compress(u64 pk[4], const fe &X, const fe &Y, const fe &zinv) {
    fe x, y;
    u64 xw[4];
    fe_mul(x, X, zinv);
    fe_mul(y, Y, zinv);
    fe_canon(pk, y);
    fe_canon(xw, x);
    pk[3] |= (xw[0] & 1) << 63;
}

// ------------------------------------------------------------------ kernels

// Each thread checks iters*BATCH keys. results[0] = match count (may exceed capacity),
// results[2+2i], results[3+2i] = low/high half of the i-th matching counter.
extern "C" __global__ void vanity_search(const i32 *__restrict__ table, const u64 *__restrict__ params,
                                         u32 *__restrict__ results, u32 iters) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 base[8];
    for (int i = 0; i < 8; i++) base[i] = (u32)params[P_BASE + i];
    u32 maxres = (u32)params[P_MAXRES];
    u64 counter = (u64)tid * ((u64)iters * BATCH);

    fe X[BATCH], Y[BATCH], Z[BATCH], Pr[BATCH];
    for (u32 it = 0; it < iters; it++, counter += BATCH) {
        for (int j = 0; j < BATCH; j++) {
            derive_point(X[j], Y[j], Z[j], table, base, counter + j);
            if (j == 0) Pr[0] = Z[0];
            else fe_mul(Pr[j], Pr[j - 1], Z[j]);
        }
        fe inv;
        fe_invert(inv, Pr[BATCH - 1]);
        for (int j = BATCH - 1; j >= 0; j--) {
            fe zinv;
            if (j > 0) { fe_mul(zinv, inv, Pr[j - 1]); fe_mul(inv, inv, Z[j]); }
            else zinv = inv;
            u64 pk[4];
            compress(pk, X[j], Y[j], zinv);
            if (match(pk, params)) {
                u32 slot = atomicAdd(&results[0], 1u);
                if (slot < maxres) {
                    u64 c = counter + j;
                    results[2 + 2 * slot] = (u32)c;
                    results[3 + 2 * slot] = (u32)(c >> 32);
                }
            }
        }
    }
}

// Correctness check: out[9*i .. 9*i+7] = public key of counter i, out[9*i+8] = match flag.
extern "C" __global__ void vanity_selftest(const i32 *__restrict__ table, const u64 *__restrict__ params,
                                           u32 *__restrict__ out, u32 n) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    u32 base[8];
    for (int i = 0; i < 8; i++) base[i] = (u32)params[P_BASE + i];
    fe X, Y, Z, zinv;
    derive_point(X, Y, Z, table, base, (u64)tid);
    fe_invert(zinv, Z);
    u64 pk[4];
    compress(pk, X, Y, zinv);
    for (int k = 0; k < 4; k++) {
        out[9 * tid + 2 * k] = (u32)pk[k];
        out[9 * tid + 2 * k + 1] = (u32)(pk[k] >> 32);
    }
    out[9 * tid + 8] = match(pk, params) ? 1u : 0u;
}
