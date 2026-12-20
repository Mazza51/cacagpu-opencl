// secp256k1 + hash160 for OpenCL (written for AMD GCN, e.g. RX 580, but plain OpenCL C 1.2).
//
// Port of the CUDA kernel in lmajowka/cacagpu (gpu/secp256k1_gpu.cu).  Same search
// algorithm (random walks, group of 2*GRP_HALF+1 keys per round, one batched field
// inversion per round, +/- symmetry), but re-expressed for AMD:
//
//   * No __int128 in OpenCL, and GCN has no native 64x64 multiply, so field elements
//     are eight little-endian 32-bit limbs and products use 32x32->64 (v_mad_u64_u32).
//   * Per-walk state and the batch-inversion prefix products live in global memory in
//     a limb-major layout ([limb][walk]) so that every wavefront access is coalesced.
//   * SHA-256 / RIPEMD-160 are emitted as straight-line code with literal constants
//     (see tools/gen_hashes.py), so nothing depends on the compiler unrolling loops.
//
// This file is generated: edit secp256k1.cl.in and run tools/gen_hashes.py.

#ifndef GRP_HALF
#define GRP_HALF 256
#endif
#define GRP_KEYS (2 * GRP_HALF + 1)

// ---------------------------------------------------------------------------
// Field arithmetic mod p = 2^256 - 2^32 - 977, eight LE 32-bit limbs,
// always fully reduced to [0, p).
// ---------------------------------------------------------------------------

typedef struct { uint v[8]; } fe;

// p limbs: v0 = 0xFFFFFC2F, v1 = 0xFFFFFFFE, v2..v7 = 0xFFFFFFFF.
#define PL(i) ((i) == 0 ? 0xFFFFFC2Fu : ((i) == 1 ? 0xFFFFFFFEu : 0xFFFFFFFFu))

inline void fe_set_zero(fe *r) {
#pragma unroll
    for (int i = 0; i < 8; i++) r->v[i] = 0u;
}
inline void fe_set_u32(fe *r, uint x) {
    r->v[0] = x;
#pragma unroll
    for (int i = 1; i < 8; i++) r->v[i] = 0u;
}
inline void fe_copy(fe *r, const fe *a) {
#pragma unroll
    for (int i = 0; i < 8; i++) r->v[i] = a->v[i];
}
inline int fe_is_zero(const fe *a) {
    return (a->v[0] | a->v[1] | a->v[2] | a->v[3] |
            a->v[4] | a->v[5] | a->v[6] | a->v[7]) == 0u;
}

// a >= p ?
inline int fe_ge_p(const fe *a) {
    uint hi = a->v[2] & a->v[3] & a->v[4] & a->v[5] & a->v[6] & a->v[7];
    if (hi != 0xFFFFFFFFu) return 0;
    if (a->v[1] != 0xFFFFFFFEu) return a->v[1] == 0xFFFFFFFFu;
    return a->v[0] >= 0xFFFFFC2Fu;
}

// r -= p, written as r += (2^256 - p) = r + 0x1000003D1 (mod 2^256).
// Caller guarantees the true value is >= p (possibly with a dropped 2^256 carry).
inline void fe_sub_p(fe *r) {
    ulong t = (ulong)r->v[0] + 0x3D1UL;
    r->v[0] = (uint)t; t >>= 32;
    t += (ulong)r->v[1] + 1UL;
    r->v[1] = (uint)t; t >>= 32;
#pragma unroll
    for (int i = 2; i < 8; i++) {
        t += (ulong)r->v[i];
        r->v[i] = (uint)t; t >>= 32;
    }
}

inline void fe_add(const fe *a, const fe *b, fe *r) {
    ulong t = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        t += (ulong)a->v[i] + b->v[i];
        r->v[i] = (uint)t; t >>= 32;
    }
    if ((uint)t || fe_ge_p(r)) fe_sub_p(r);
}

inline void fe_sub(const fe *a, const fe *b, fe *r) {
    ulong borrow = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        ulong d = (ulong)a->v[i] - b->v[i] - borrow;
        r->v[i] = (uint)d;
        borrow = (d >> 63) & 1UL;
    }
    if (borrow) {                       // negative: add p back
        ulong t = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            t += (ulong)r->v[i] + PL(i);
            r->v[i] = (uint)t; t >>= 32;
        }
    }
}

// r = -a mod p
inline void fe_neg(const fe *a, fe *r) {
    if (fe_is_zero(a)) { fe_set_zero(r); return; }
    ulong borrow = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        ulong d = (ulong)PL(i) - a->v[i] - borrow;
        r->v[i] = (uint)d;
        borrow = (d >> 63) & 1UL;
    }
}

// 256x256 -> 512-bit schoolbook product (16 LE 32-bit limbs).
inline void mul_wide(const uint *a, const uint *b, uint *t) {
#pragma unroll
    for (int i = 0; i < 16; i++) t[i] = 0u;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        ulong carry = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            ulong cur = (ulong)a[i] * b[j] + t[i + j] + carry;
            t[i + j] = (uint)cur;
            carry = cur >> 32;
        }
        t[i + 8] = (uint)carry;
    }
}

// r += of * c, where c = 2^32 + 977 (2^256 == c mod p); of < 2^35.
// Returns the carry out of bit 256 (0 or 1).
inline uint fe_fold(fe *r, ulong of) {
    ulong p977 = of * 977UL;                    // < 2^45
    ulong w = (p977 >> 32) + of;                // contribution from limb 1 upwards
    ulong t = (ulong)r->v[0] + (uint)p977;
    r->v[0] = (uint)t; t >>= 32;
    t += (ulong)r->v[1] + (uint)w;
    r->v[1] = (uint)t; t >>= 32;
    t += (ulong)r->v[2] + (uint)(w >> 32);
    r->v[2] = (uint)t; t >>= 32;
#pragma unroll
    for (int i = 3; i < 8; i++) {
        t += (ulong)r->v[i];
        r->v[i] = (uint)t; t >>= 32;
    }
    return (uint)t;
}

// 512-bit value (16 limbs) mod p.  value = lo + hi*2^256 == lo + hi*c.
inline void fe_reduce_wide(const uint *t, fe *r) {
    uint m[8];
    ulong carry = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        // limb i of hi*c = hi[i]*977 + hi[i-1] (from the 2^32 term) + carry
        ulong cur = (ulong)t[8 + i] * 977UL + (i > 0 ? (ulong)t[7 + i] : 0UL) + carry;
        m[i] = (uint)cur;
        carry = cur >> 32;
    }
    ulong m8 = carry + t[15];                   // limb 8 of hi*c, < 2^33

    ulong acc = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        acc += (ulong)t[i] + m[i];
        r->v[i] = (uint)acc; acc >>= 32;
    }
    ulong of = m8 + acc;                        // overflow past 2^256, < 2^34
    if (of) {
        uint c2 = fe_fold(r, of);
        // If this wrapped, the value left is < 2^67, so adding c once more cannot wrap.
        if (c2) fe_fold(r, 1UL);
    }
    if (fe_ge_p(r)) fe_sub_p(r);
}

inline void fe_mul(const fe *a, const fe *b, fe *r) {
    uint t[16];
    mul_wide(a->v, b->v, t);
    fe_reduce_wide(t, r);
}
inline void fe_sqr(const fe *a, fe *r) { fe_mul(a, a, r); }

// r = a^(2^n) (r may alias a).
inline void fe_sqr_n(fe *r, const fe *a, int n) {
    fe_sqr(a, r);
#pragma nounroll
    for (int i = 1; i < n; i++) fe_sqr(r, r);
}

// a^(p-2) via the libsecp256k1 addition chain (~255 squarings, ~15 multiplies).
inline void fe_inv(const fe *a, fe *r) {
    fe x2, x3, x6, x9, x11, x22, x44, x88, x176, x220, x223, t1;

    fe_sqr(a, &x2);   fe_mul(&x2, a, &x2);
    fe_sqr(&x2, &x3); fe_mul(&x3, a, &x3);

    fe_sqr_n(&x6, &x3, 3);    fe_mul(&x6, &x3, &x6);
    fe_sqr_n(&x9, &x6, 3);    fe_mul(&x9, &x3, &x9);
    fe_sqr_n(&x11, &x9, 2);   fe_mul(&x11, &x2, &x11);
    fe_sqr_n(&x22, &x11, 11); fe_mul(&x22, &x11, &x22);
    fe_sqr_n(&x44, &x22, 22); fe_mul(&x44, &x22, &x44);
    fe_sqr_n(&x88, &x44, 44); fe_mul(&x88, &x44, &x88);
    fe_sqr_n(&x176, &x88, 88);fe_mul(&x176, &x88, &x176);
    fe_sqr_n(&x220, &x176, 44);fe_mul(&x220, &x44, &x220);
    fe_sqr_n(&x223, &x220, 3);fe_mul(&x223, &x3, &x223);

    fe_sqr_n(&t1, &x223, 23); fe_mul(&t1, &x22, &t1);
    fe_sqr_n(&t1, &t1, 5);    fe_mul(&t1, a, &t1);
    fe_sqr_n(&t1, &t1, 3);    fe_mul(&t1, &x2, &t1);
    fe_sqr_n(&t1, &t1, 2);    fe_mul(&t1, a, r);
}

inline void fe_mul2(const fe *a, fe *r) { fe_add(a, a, r); }
inline void fe_mul3(const fe *a, fe *r) { fe t; fe_add(a, a, &t); fe_add(&t, a, r); }

// ---------------------------------------------------------------------------
// EC arithmetic (Jacobian, a = 0)
// ---------------------------------------------------------------------------

typedef struct { fe X, Y, Z; } ECPoint;

// Generator G, LE 32-bit limbs.
#define GX_INIT {{0x16F81798u, 0x59F2815Bu, 0x2DCE28D9u, 0x029BFCDBu, \
                  0xCE870B07u, 0x55A06295u, 0xF9DCBBACu, 0x79BE667Eu}}
#define GY_INIT {{0xFB10D4B8u, 0x9C47D08Fu, 0xA6855419u, 0xFD17B448u, \
                  0x0E1108A8u, 0x5DA4FBFCu, 0x26A3C465u, 0x483ADA77u}}

// dbl-2009-l
inline void point_double(const ECPoint *p, ECPoint *r) {
    if (fe_is_zero(&p->Z) || fe_is_zero(&p->Y)) {
        fe_set_zero(&r->X); fe_set_u32(&r->Y, 1u); fe_set_zero(&r->Z);
        return;
    }
    fe A, B, Cc, D, E, F, t, t2;
    fe_sqr(&p->X, &A);
    fe_sqr(&p->Y, &B);
    fe_sqr(&B, &Cc);
    fe_add(&p->X, &B, &t);
    fe_sqr(&t, &t);
    fe_sub(&t, &A, &t);
    fe_sub(&t, &Cc, &t);
    fe_mul2(&t, &D);
    fe_mul3(&A, &E);
    fe_sqr(&E, &F);
    fe_mul2(&D, &t);
    fe_sub(&F, &t, &r->X);
    fe_sub(&D, &r->X, &t);
    fe_mul(&E, &t, &t);
    fe_mul2(&Cc, &t2); fe_mul2(&t2, &t2); fe_mul2(&t2, &t2);
    fe_sub(&t, &t2, &r->Y);
    fe_mul(&p->Y, &p->Z, &t);
    fe_mul2(&t, &r->Z);
}

// madd-2007-bl: Jacobian p + affine (qx, qy)
inline void point_add_affine(const ECPoint *p, const fe *qx, const fe *qy, ECPoint *r) {
    if (fe_is_zero(&p->Z)) {
        fe_copy(&r->X, qx); fe_copy(&r->Y, qy); fe_set_u32(&r->Z, 1u);
        return;
    }
    fe Z1Z1, U2, S2, H, HH, I, J, rr, V, t, t2;
    fe_sqr(&p->Z, &Z1Z1);
    fe_mul(qx, &Z1Z1, &U2);
    fe_mul(&p->Z, &Z1Z1, &t);
    fe_mul(qy, &t, &S2);
    fe_sub(&U2, &p->X, &H);
    if (fe_is_zero(&H)) {
        fe_sub(&S2, &p->Y, &t);
        if (fe_is_zero(&t)) { point_double(p, r); return; }
        fe_set_zero(&r->X); fe_set_u32(&r->Y, 1u); fe_set_zero(&r->Z);
        return;
    }
    fe_sqr(&H, &HH);
    fe_mul2(&HH, &I); fe_mul2(&I, &I);
    fe_mul(&H, &I, &J);
    fe_sub(&S2, &p->Y, &t);
    fe_mul2(&t, &rr);
    fe_mul(&p->X, &I, &V);
    fe_sqr(&rr, &t);
    fe_sub(&t, &J, &t);
    fe_mul2(&V, &t2);
    fe_sub(&t, &t2, &r->X);
    fe_sub(&V, &r->X, &t);
    fe_mul(&rr, &t, &t);
    fe_mul(&p->Y, &J, &t2);
    fe_mul2(&t2, &t2);
    fe_sub(&t, &t2, &r->Y);
    fe_add(&p->Z, &H, &t);
    fe_sqr(&t, &t);
    fe_sub(&t, &Z1Z1, &t);
    fe_sub(&t, &HH, &r->Z);
}

// R = k*G by double-and-add; k = 8 LE 32-bit limbs.  Used only for seeding / tests.
inline void scalar_mul_base(const uint *k, ECPoint *r) {
    fe gx = GX_INIT;
    fe gy = GY_INIT;
    fe_set_zero(&r->X); fe_set_u32(&r->Y, 1u); fe_set_zero(&r->Z);   // infinity
#pragma nounroll
    for (int limb = 7; limb >= 0; limb--) {
        uint e = k[limb];
#pragma nounroll
        for (int bit = 31; bit >= 0; bit--) {
            ECPoint t;
            point_double(r, &t);
            *r = t;
            if ((e >> bit) & 1u) {
                ECPoint t2;
                point_add_affine(r, &gx, &gy, &t2);
                *r = t2;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// SHA-256 / RIPEMD-160 (single block each, straight-line generated code)
// ---------------------------------------------------------------------------

#define ROTR(x, n) rotate((uint)(x), (uint)(32 - (n)))
#define SIG0(x) (ROTR(x, 7) ^ ROTR(x, 18) ^ ((x) >> 3))
#define SIG1(x) (ROTR(x, 17) ^ ROTR(x, 19) ^ ((x) >> 10))
#define EP0(x)  (ROTR(x, 2) ^ ROTR(x, 13) ^ ROTR(x, 22))
#define EP1(x)  (ROTR(x, 6) ^ ROTR(x, 11) ^ ROTR(x, 25))
#define CHF(x, y, z)  bitselect((z), (y), (x))
#define MAJF(x, y, z) bitselect((y), (x), (y) ^ (z))
#define BSWAP32(x) ((((x) & 0xFFu) << 24) | (((x) & 0xFF00u) << 8) | \
                    (((x) >> 8) & 0xFF00u) | ((x) >> 24))

inline void sha256_pubkey(const fe *px, uint oddY, uint st[8]) {
    // x as eight big-endian words, X0 most significant.
    const uint X0 = px->v[7];
    const uint X1 = px->v[6];
    const uint X2 = px->v[5];
    const uint X3 = px->v[4];
    const uint X4 = px->v[3];
    const uint X5 = px->v[2];
    const uint X6 = px->v[1];
    const uint X7 = px->v[0];
    uint w0 = ((oddY ? 0x03u : 0x02u) << 24) | (X0 >> 8);
    uint w1 = (X0 << 24) | (X1 >> 8);
    uint w2 = (X1 << 24) | (X2 >> 8);
    uint w3 = (X2 << 24) | (X3 >> 8);
    uint w4 = (X3 << 24) | (X4 >> 8);
    uint w5 = (X4 << 24) | (X5 >> 8);
    uint w6 = (X5 << 24) | (X6 >> 8);
    uint w7 = (X6 << 24) | (X7 >> 8);
    uint w8 = (X7 << 24) | 0x00800000u;
    uint w9 = 0u;
    uint w10 = 0u;
    uint w11 = 0u;
    uint w12 = 0u;
    uint w13 = 0u;
    uint w14 = 0u;
    uint w15 = 0x00000108u;
    uint a = 0x6a09e667u;
    uint b = 0xbb67ae85u;
    uint c = 0x3c6ef372u;
    uint d = 0xa54ff53au;
    uint e = 0x510e527fu;
    uint f = 0x9b05688cu;
    uint g = 0x1f83d9abu;
    uint h = 0x5be0cd19u;
    uint t1, t2;
    t1 = h + EP1(e) + CHF(e,f,g) + 0x428a2f98u + w0;
    t2 = EP0(a) + MAJF(a,b,c);
    d += t1; h = t1 + t2;
    t1 = g + EP1(d) + CHF(d,e,f) + 0x71374491u + w1;
    t2 = EP0(h) + MAJF(h,a,b);
    c += t1; g = t1 + t2;
    t1 = f + EP1(c) + CHF(c,d,e) + 0xb5c0fbcfu + w2;
    t2 = EP0(g) + MAJF(g,h,a);
    b += t1; f = t1 + t2;
    t1 = e + EP1(b) + CHF(b,c,d) + 0xe9b5dba5u + w3;
    t2 = EP0(f) + MAJF(f,g,h);
    a += t1; e = t1 + t2;
    t1 = d + EP1(a) + CHF(a,b,c) + 0x3956c25bu + w4;
    t2 = EP0(e) + MAJF(e,f,g);
    h += t1; d = t1 + t2;
    t1 = c + EP1(h) + CHF(h,a,b) + 0x59f111f1u + w5;
    t2 = EP0(d) + MAJF(d,e,f);
    g += t1; c = t1 + t2;
    t1 = b + EP1(g) + CHF(g,h,a) + 0x923f82a4u + w6;
    t2 = EP0(c) + MAJF(c,d,e);
    f += t1; b = t1 + t2;
    t1 = a + EP1(f) + CHF(f,g,h) + 0xab1c5ed5u + w7;
    t2 = EP0(b) + MAJF(b,c,d);
    e += t1; a = t1 + t2;
    t1 = h + EP1(e) + CHF(e,f,g) + 0xd807aa98u + w8;
    t2 = EP0(a) + MAJF(a,b,c);
    d += t1; h = t1 + t2;
    t1 = g + EP1(d) + CHF(d,e,f) + 0x12835b01u + w9;
    t2 = EP0(h) + MAJF(h,a,b);
    c += t1; g = t1 + t2;
    t1 = f + EP1(c) + CHF(c,d,e) + 0x243185beu + w10;
    t2 = EP0(g) + MAJF(g,h,a);
    b += t1; f = t1 + t2;
    t1 = e + EP1(b) + CHF(b,c,d) + 0x550c7dc3u + w11;
    t2 = EP0(f) + MAJF(f,g,h);
    a += t1; e = t1 + t2;
    t1 = d + EP1(a) + CHF(a,b,c) + 0x72be5d74u + w12;
    t2 = EP0(e) + MAJF(e,f,g);
    h += t1; d = t1 + t2;
    t1 = c + EP1(h) + CHF(h,a,b) + 0x80deb1feu + w13;
    t2 = EP0(d) + MAJF(d,e,f);
    g += t1; c = t1 + t2;
    t1 = b + EP1(g) + CHF(g,h,a) + 0x9bdc06a7u + w14;
    t2 = EP0(c) + MAJF(c,d,e);
    f += t1; b = t1 + t2;
    t1 = a + EP1(f) + CHF(f,g,h) + 0xc19bf174u + w15;
    t2 = EP0(b) + MAJF(b,c,d);
    e += t1; a = t1 + t2;
    w0 += SIG0(w1) + w9 + SIG1(w14);
    t1 = h + EP1(e) + CHF(e,f,g) + 0xe49b69c1u + w0;
    t2 = EP0(a) + MAJF(a,b,c);
    d += t1; h = t1 + t2;
    w1 += SIG0(w2) + w10 + SIG1(w15);
    t1 = g + EP1(d) + CHF(d,e,f) + 0xefbe4786u + w1;
    t2 = EP0(h) + MAJF(h,a,b);
    c += t1; g = t1 + t2;
    w2 += SIG0(w3) + w11 + SIG1(w0);
    t1 = f + EP1(c) + CHF(c,d,e) + 0x0fc19dc6u + w2;
    t2 = EP0(g) + MAJF(g,h,a);
    b += t1; f = t1 + t2;
    w3 += SIG0(w4) + w12 + SIG1(w1);
    t1 = e + EP1(b) + CHF(b,c,d) + 0x240ca1ccu + w3;
    t2 = EP0(f) + MAJF(f,g,h);
    a += t1; e = t1 + t2;
    w4 += SIG0(w5) + w13 + SIG1(w2);
    t1 = d + EP1(a) + CHF(a,b,c) + 0x2de92c6fu + w4;
    t2 = EP0(e) + MAJF(e,f,g);
    h += t1; d = t1 + t2;
    w5 += SIG0(w6) + w14 + SIG1(w3);
    t1 = c + EP1(h) + CHF(h,a,b) + 0x4a7484aau + w5;
    t2 = EP0(d) + MAJF(d,e,f);
    g += t1; c = t1 + t2;
    w6 += SIG0(w7) + w15 + SIG1(w4);
    t1 = b + EP1(g) + CHF(g,h,a) + 0x5cb0a9dcu + w6;
    t2 = EP0(c) + MAJF(c,d,e);
    f += t1; b = t1 + t2;
    w7 += SIG0(w8) + w0 + SIG1(w5);
    t1 = a + EP1(f) + CHF(f,g,h) + 0x76f988dau + w7;
    t2 = EP0(b) + MAJF(b,c,d);
    e += t1; a = t1 + t2;
    w8 += SIG0(w9) + w1 + SIG1(w6);
    t1 = h + EP1(e) + CHF(e,f,g) + 0x983e5152u + w8;
    t2 = EP0(a) + MAJF(a,b,c);
    d += t1; h = t1 + t2;
    w9 += SIG0(w10) + w2 + SIG1(w7);
    t1 = g + EP1(d) + CHF(d,e,f) + 0xa831c66du + w9;
    t2 = EP0(h) + MAJF(h,a,b);
    c += t1; g = t1 + t2;
    w10 += SIG0(w11) + w3 + SIG1(w8);
    t1 = f + EP1(c) + CHF(c,d,e) + 0xb00327c8u + w10;
    t2 = EP0(g) + MAJF(g,h,a);
    b += t1; f = t1 + t2;
    w11 += SIG0(w12) + w4 + SIG1(w9);
    t1 = e + EP1(b) + CHF(b,c,d) + 0xbf597fc7u + w11;
    t2 = EP0(f) + MAJF(f,g,h);
    a += t1; e = t1 + t2;
    w12 += SIG0(w13) + w5 + SIG1(w10);
    t1 = d + EP1(a) + CHF(a,b,c) + 0xc6e00bf3u + w12;
    t2 = EP0(e) + MAJF(e,f,g);
    h += t1; d = t1 + t2;
    w13 += SIG0(w14) + w6 + SIG1(w11);
    t1 = c + EP1(h) + CHF(h,a,b) + 0xd5a79147u + w13;
    t2 = EP0(d) + MAJF(d,e,f);
    g += t1; c = t1 + t2;
    w14 += SIG0(w15) + w7 + SIG1(w12);
    t1 = b + EP1(g) + CHF(g,h,a) + 0x06ca6351u + w14;
    t2 = EP0(c) + MAJF(c,d,e);
    f += t1; b = t1 + t2;
    w15 += SIG0(w0) + w8 + SIG1(w13);
    t1 = a + EP1(f) + CHF(f,g,h) + 0x14292967u + w15;
    t2 = EP0(b) + MAJF(b,c,d);
    e += t1; a = t1 + t2;
    w0 += SIG0(w1) + w9 + SIG1(w14);
    t1 = h + EP1(e) + CHF(e,f,g) + 0x27b70a85u + w0;
    t2 = EP0(a) + MAJF(a,b,c);
    d += t1; h = t1 + t2;
    w1 += SIG0(w2) + w10 + SIG1(w15);
    t1 = g + EP1(d) + CHF(d,e,f) + 0x2e1b2138u + w1;
    t2 = EP0(h) + MAJF(h,a,b);
    c += t1; g = t1 + t2;
    w2 += SIG0(w3) + w11 + SIG1(w0);
    t1 = f + EP1(c) + CHF(c,d,e) + 0x4d2c6dfcu + w2;
    t2 = EP0(g) + MAJF(g,h,a);
    b += t1; f = t1 + t2;
    w3 += SIG0(w4) + w12 + SIG1(w1);
    t1 = e + EP1(b) + CHF(b,c,d) + 0x53380d13u + w3;
    t2 = EP0(f) + MAJF(f,g,h);
    a += t1; e = t1 + t2;
    w4 += SIG0(w5) + w13 + SIG1(w2);
    t1 = d + EP1(a) + CHF(a,b,c) + 0x650a7354u + w4;
    t2 = EP0(e) + MAJF(e,f,g);
    h += t1; d = t1 + t2;
    w5 += SIG0(w6) + w14 + SIG1(w3);
    t1 = c + EP1(h) + CHF(h,a,b) + 0x766a0abbu + w5;
    t2 = EP0(d) + MAJF(d,e,f);
    g += t1; c = t1 + t2;
    w6 += SIG0(w7) + w15 + SIG1(w4);
    t1 = b + EP1(g) + CHF(g,h,a) + 0x81c2c92eu + w6;
    t2 = EP0(c) + MAJF(c,d,e);
    f += t1; b = t1 + t2;
    w7 += SIG0(w8) + w0 + SIG1(w5);
    t1 = a + EP1(f) + CHF(f,g,h) + 0x92722c85u + w7;
    t2 = EP0(b) + MAJF(b,c,d);
    e += t1; a = t1 + t2;
    w8 += SIG0(w9) + w1 + SIG1(w6);
    t1 = h + EP1(e) + CHF(e,f,g) + 0xa2bfe8a1u + w8;
    t2 = EP0(a) + MAJF(a,b,c);
    d += t1; h = t1 + t2;
    w9 += SIG0(w10) + w2 + SIG1(w7);
    t1 = g + EP1(d) + CHF(d,e,f) + 0xa81a664bu + w9;
    t2 = EP0(h) + MAJF(h,a,b);
    c += t1; g = t1 + t2;
    w10 += SIG0(w11) + w3 + SIG1(w8);
    t1 = f + EP1(c) + CHF(c,d,e) + 0xc24b8b70u + w10;
    t2 = EP0(g) + MAJF(g,h,a);
    b += t1; f = t1 + t2;
    w11 += SIG0(w12) + w4 + SIG1(w9);
    t1 = e + EP1(b) + CHF(b,c,d) + 0xc76c51a3u + w11;
    t2 = EP0(f) + MAJF(f,g,h);
    a += t1; e = t1 + t2;
    w12 += SIG0(w13) + w5 + SIG1(w10);
    t1 = d + EP1(a) + CHF(a,b,c) + 0xd192e819u + w12;
    t2 = EP0(e) + MAJF(e,f,g);
    h += t1; d = t1 + t2;
    w13 += SIG0(w14) + w6 + SIG1(w11);
    t1 = c + EP1(h) + CHF(h,a,b) + 0xd6990624u + w13;
    t2 = EP0(d) + MAJF(d,e,f);
    g += t1; c = t1 + t2;
    w14 += SIG0(w15) + w7 + SIG1(w12);
    t1 = b + EP1(g) + CHF(g,h,a) + 0xf40e3585u + w14;
    t2 = EP0(c) + MAJF(c,d,e);
    f += t1; b = t1 + t2;
    w15 += SIG0(w0) + w8 + SIG1(w13);
    t1 = a + EP1(f) + CHF(f,g,h) + 0x106aa070u + w15;
    t2 = EP0(b) + MAJF(b,c,d);
    e += t1; a = t1 + t2;
    w0 += SIG0(w1) + w9 + SIG1(w14);
    t1 = h + EP1(e) + CHF(e,f,g) + 0x19a4c116u + w0;
    t2 = EP0(a) + MAJF(a,b,c);
    d += t1; h = t1 + t2;
    w1 += SIG0(w2) + w10 + SIG1(w15);
    t1 = g + EP1(d) + CHF(d,e,f) + 0x1e376c08u + w1;
    t2 = EP0(h) + MAJF(h,a,b);
    c += t1; g = t1 + t2;
    w2 += SIG0(w3) + w11 + SIG1(w0);
    t1 = f + EP1(c) + CHF(c,d,e) + 0x2748774cu + w2;
    t2 = EP0(g) + MAJF(g,h,a);
    b += t1; f = t1 + t2;
    w3 += SIG0(w4) + w12 + SIG1(w1);
    t1 = e + EP1(b) + CHF(b,c,d) + 0x34b0bcb5u + w3;
    t2 = EP0(f) + MAJF(f,g,h);
    a += t1; e = t1 + t2;
    w4 += SIG0(w5) + w13 + SIG1(w2);
    t1 = d + EP1(a) + CHF(a,b,c) + 0x391c0cb3u + w4;
    t2 = EP0(e) + MAJF(e,f,g);
    h += t1; d = t1 + t2;
    w5 += SIG0(w6) + w14 + SIG1(w3);
    t1 = c + EP1(h) + CHF(h,a,b) + 0x4ed8aa4au + w5;
    t2 = EP0(d) + MAJF(d,e,f);
    g += t1; c = t1 + t2;
    w6 += SIG0(w7) + w15 + SIG1(w4);
    t1 = b + EP1(g) + CHF(g,h,a) + 0x5b9cca4fu + w6;
    t2 = EP0(c) + MAJF(c,d,e);
    f += t1; b = t1 + t2;
    w7 += SIG0(w8) + w0 + SIG1(w5);
    t1 = a + EP1(f) + CHF(f,g,h) + 0x682e6ff3u + w7;
    t2 = EP0(b) + MAJF(b,c,d);
    e += t1; a = t1 + t2;
    w8 += SIG0(w9) + w1 + SIG1(w6);
    t1 = h + EP1(e) + CHF(e,f,g) + 0x748f82eeu + w8;
    t2 = EP0(a) + MAJF(a,b,c);
    d += t1; h = t1 + t2;
    w9 += SIG0(w10) + w2 + SIG1(w7);
    t1 = g + EP1(d) + CHF(d,e,f) + 0x78a5636fu + w9;
    t2 = EP0(h) + MAJF(h,a,b);
    c += t1; g = t1 + t2;
    w10 += SIG0(w11) + w3 + SIG1(w8);
    t1 = f + EP1(c) + CHF(c,d,e) + 0x84c87814u + w10;
    t2 = EP0(g) + MAJF(g,h,a);
    b += t1; f = t1 + t2;
    w11 += SIG0(w12) + w4 + SIG1(w9);
    t1 = e + EP1(b) + CHF(b,c,d) + 0x8cc70208u + w11;
    t2 = EP0(f) + MAJF(f,g,h);
    a += t1; e = t1 + t2;
    w12 += SIG0(w13) + w5 + SIG1(w10);
    t1 = d + EP1(a) + CHF(a,b,c) + 0x90befffau + w12;
    t2 = EP0(e) + MAJF(e,f,g);
    h += t1; d = t1 + t2;
    w13 += SIG0(w14) + w6 + SIG1(w11);
    t1 = c + EP1(h) + CHF(h,a,b) + 0xa4506cebu + w13;
    t2 = EP0(d) + MAJF(d,e,f);
    g += t1; c = t1 + t2;
    w14 += SIG0(w15) + w7 + SIG1(w12);
    t1 = b + EP1(g) + CHF(g,h,a) + 0xbef9a3f7u + w14;
    t2 = EP0(c) + MAJF(c,d,e);
    f += t1; b = t1 + t2;
    w15 += SIG0(w0) + w8 + SIG1(w13);
    t1 = a + EP1(f) + CHF(f,g,h) + 0xc67178f2u + w15;
    t2 = EP0(b) + MAJF(b,c,d);
    e += t1; a = t1 + t2;
    st[0] = 0x6a09e667u + a;
    st[1] = 0xbb67ae85u + b;
    st[2] = 0x3c6ef372u + c;
    st[3] = 0xa54ff53au + d;
    st[4] = 0x510e527fu + e;
    st[5] = 0x9b05688cu + f;
    st[6] = 0x1f83d9abu + g;
    st[7] = 0x5be0cd19u + h;
}

inline void ripemd160_sha(const uint sh[8], uint out[5]) {
    const uint x0 = BSWAP32(sh[0]);
    const uint x1 = BSWAP32(sh[1]);
    const uint x2 = BSWAP32(sh[2]);
    const uint x3 = BSWAP32(sh[3]);
    const uint x4 = BSWAP32(sh[4]);
    const uint x5 = BSWAP32(sh[5]);
    const uint x6 = BSWAP32(sh[6]);
    const uint x7 = BSWAP32(sh[7]);
    const uint x8 = 0x00000080u;
    const uint x9 = 0u;
    const uint x10 = 0u;
    const uint x11 = 0u;
    const uint x12 = 0u;
    const uint x13 = 0u;
    const uint x14 = 0x00000100u;
    const uint x15 = 0u;
    uint al = 0x67452301u;
    uint bl = 0xefcdab89u;
    uint cl = 0x98badcfeu;
    uint dl = 0x10325476u;
    uint el = 0xc3d2e1f0u;
    uint ar = 0x67452301u;
    uint br = 0xefcdab89u;
    uint cr = 0x98badcfeu;
    uint dr = 0x10325476u;
    uint er = 0xc3d2e1f0u;
    al = rotate(al + (bl ^ cl ^ dl) + x0 + 0x00000000u, (uint)11) + el; cl = rotate(cl, 10u);
    el = rotate(el + (al ^ bl ^ cl) + x1 + 0x00000000u, (uint)14) + dl; bl = rotate(bl, 10u);
    dl = rotate(dl + (el ^ al ^ bl) + x2 + 0x00000000u, (uint)15) + cl; al = rotate(al, 10u);
    cl = rotate(cl + (dl ^ el ^ al) + x3 + 0x00000000u, (uint)12) + bl; el = rotate(el, 10u);
    bl = rotate(bl + (cl ^ dl ^ el) + x4 + 0x00000000u, (uint)5) + al; dl = rotate(dl, 10u);
    al = rotate(al + (bl ^ cl ^ dl) + x5 + 0x00000000u, (uint)8) + el; cl = rotate(cl, 10u);
    el = rotate(el + (al ^ bl ^ cl) + x6 + 0x00000000u, (uint)7) + dl; bl = rotate(bl, 10u);
    dl = rotate(dl + (el ^ al ^ bl) + x7 + 0x00000000u, (uint)9) + cl; al = rotate(al, 10u);
    cl = rotate(cl + (dl ^ el ^ al) + x8 + 0x00000000u, (uint)11) + bl; el = rotate(el, 10u);
    bl = rotate(bl + (cl ^ dl ^ el) + x9 + 0x00000000u, (uint)13) + al; dl = rotate(dl, 10u);
    al = rotate(al + (bl ^ cl ^ dl) + x10 + 0x00000000u, (uint)14) + el; cl = rotate(cl, 10u);
    el = rotate(el + (al ^ bl ^ cl) + x11 + 0x00000000u, (uint)15) + dl; bl = rotate(bl, 10u);
    dl = rotate(dl + (el ^ al ^ bl) + x12 + 0x00000000u, (uint)6) + cl; al = rotate(al, 10u);
    cl = rotate(cl + (dl ^ el ^ al) + x13 + 0x00000000u, (uint)7) + bl; el = rotate(el, 10u);
    bl = rotate(bl + (cl ^ dl ^ el) + x14 + 0x00000000u, (uint)9) + al; dl = rotate(dl, 10u);
    al = rotate(al + (bl ^ cl ^ dl) + x15 + 0x00000000u, (uint)8) + el; cl = rotate(cl, 10u);
    el = rotate(el + bitselect(cl, bl, al) + x7 + 0x5a827999u, (uint)7) + dl; bl = rotate(bl, 10u);
    dl = rotate(dl + bitselect(bl, al, el) + x4 + 0x5a827999u, (uint)6) + cl; al = rotate(al, 10u);
    cl = rotate(cl + bitselect(al, el, dl) + x13 + 0x5a827999u, (uint)8) + bl; el = rotate(el, 10u);
    bl = rotate(bl + bitselect(el, dl, cl) + x1 + 0x5a827999u, (uint)13) + al; dl = rotate(dl, 10u);
    al = rotate(al + bitselect(dl, cl, bl) + x10 + 0x5a827999u, (uint)11) + el; cl = rotate(cl, 10u);
    el = rotate(el + bitselect(cl, bl, al) + x6 + 0x5a827999u, (uint)9) + dl; bl = rotate(bl, 10u);
    dl = rotate(dl + bitselect(bl, al, el) + x15 + 0x5a827999u, (uint)7) + cl; al = rotate(al, 10u);
    cl = rotate(cl + bitselect(al, el, dl) + x3 + 0x5a827999u, (uint)15) + bl; el = rotate(el, 10u);
    bl = rotate(bl + bitselect(el, dl, cl) + x12 + 0x5a827999u, (uint)7) + al; dl = rotate(dl, 10u);
    al = rotate(al + bitselect(dl, cl, bl) + x0 + 0x5a827999u, (uint)12) + el; cl = rotate(cl, 10u);
    el = rotate(el + bitselect(cl, bl, al) + x9 + 0x5a827999u, (uint)15) + dl; bl = rotate(bl, 10u);
    dl = rotate(dl + bitselect(bl, al, el) + x5 + 0x5a827999u, (uint)9) + cl; al = rotate(al, 10u);
    cl = rotate(cl + bitselect(al, el, dl) + x2 + 0x5a827999u, (uint)11) + bl; el = rotate(el, 10u);
    bl = rotate(bl + bitselect(el, dl, cl) + x14 + 0x5a827999u, (uint)7) + al; dl = rotate(dl, 10u);
    al = rotate(al + bitselect(dl, cl, bl) + x11 + 0x5a827999u, (uint)13) + el; cl = rotate(cl, 10u);
    el = rotate(el + bitselect(cl, bl, al) + x8 + 0x5a827999u, (uint)12) + dl; bl = rotate(bl, 10u);
    dl = rotate(dl + ((el | ~al) ^ bl) + x3 + 0x6ed9eba1u, (uint)11) + cl; al = rotate(al, 10u);
    cl = rotate(cl + ((dl | ~el) ^ al) + x10 + 0x6ed9eba1u, (uint)13) + bl; el = rotate(el, 10u);
    bl = rotate(bl + ((cl | ~dl) ^ el) + x14 + 0x6ed9eba1u, (uint)6) + al; dl = rotate(dl, 10u);
    al = rotate(al + ((bl | ~cl) ^ dl) + x4 + 0x6ed9eba1u, (uint)7) + el; cl = rotate(cl, 10u);
    el = rotate(el + ((al | ~bl) ^ cl) + x9 + 0x6ed9eba1u, (uint)14) + dl; bl = rotate(bl, 10u);
    dl = rotate(dl + ((el | ~al) ^ bl) + x15 + 0x6ed9eba1u, (uint)9) + cl; al = rotate(al, 10u);
    cl = rotate(cl + ((dl | ~el) ^ al) + x8 + 0x6ed9eba1u, (uint)13) + bl; el = rotate(el, 10u);
    bl = rotate(bl + ((cl | ~dl) ^ el) + x1 + 0x6ed9eba1u, (uint)15) + al; dl = rotate(dl, 10u);
    al = rotate(al + ((bl | ~cl) ^ dl) + x2 + 0x6ed9eba1u, (uint)14) + el; cl = rotate(cl, 10u);
    el = rotate(el + ((al | ~bl) ^ cl) + x7 + 0x6ed9eba1u, (uint)8) + dl; bl = rotate(bl, 10u);
    dl = rotate(dl + ((el | ~al) ^ bl) + x0 + 0x6ed9eba1u, (uint)13) + cl; al = rotate(al, 10u);
    cl = rotate(cl + ((dl | ~el) ^ al) + x6 + 0x6ed9eba1u, (uint)6) + bl; el = rotate(el, 10u);
    bl = rotate(bl + ((cl | ~dl) ^ el) + x13 + 0x6ed9eba1u, (uint)5) + al; dl = rotate(dl, 10u);
    al = rotate(al + ((bl | ~cl) ^ dl) + x11 + 0x6ed9eba1u, (uint)12) + el; cl = rotate(cl, 10u);
    el = rotate(el + ((al | ~bl) ^ cl) + x5 + 0x6ed9eba1u, (uint)7) + dl; bl = rotate(bl, 10u);
    dl = rotate(dl + ((el | ~al) ^ bl) + x12 + 0x6ed9eba1u, (uint)5) + cl; al = rotate(al, 10u);
    cl = rotate(cl + bitselect(el, dl, al) + x1 + 0x8f1bbcdcu, (uint)11) + bl; el = rotate(el, 10u);
    bl = rotate(bl + bitselect(dl, cl, el) + x9 + 0x8f1bbcdcu, (uint)12) + al; dl = rotate(dl, 10u);
    al = rotate(al + bitselect(cl, bl, dl) + x11 + 0x8f1bbcdcu, (uint)14) + el; cl = rotate(cl, 10u);
    el = rotate(el + bitselect(bl, al, cl) + x10 + 0x8f1bbcdcu, (uint)15) + dl; bl = rotate(bl, 10u);
    dl = rotate(dl + bitselect(al, el, bl) + x0 + 0x8f1bbcdcu, (uint)14) + cl; al = rotate(al, 10u);
    cl = rotate(cl + bitselect(el, dl, al) + x8 + 0x8f1bbcdcu, (uint)15) + bl; el = rotate(el, 10u);
    bl = rotate(bl + bitselect(dl, cl, el) + x12 + 0x8f1bbcdcu, (uint)9) + al; dl = rotate(dl, 10u);
    al = rotate(al + bitselect(cl, bl, dl) + x4 + 0x8f1bbcdcu, (uint)8) + el; cl = rotate(cl, 10u);
    el = rotate(el + bitselect(bl, al, cl) + x13 + 0x8f1bbcdcu, (uint)9) + dl; bl = rotate(bl, 10u);
    dl = rotate(dl + bitselect(al, el, bl) + x3 + 0x8f1bbcdcu, (uint)14) + cl; al = rotate(al, 10u);
    cl = rotate(cl + bitselect(el, dl, al) + x7 + 0x8f1bbcdcu, (uint)5) + bl; el = rotate(el, 10u);
    bl = rotate(bl + bitselect(dl, cl, el) + x15 + 0x8f1bbcdcu, (uint)6) + al; dl = rotate(dl, 10u);
    al = rotate(al + bitselect(cl, bl, dl) + x14 + 0x8f1bbcdcu, (uint)8) + el; cl = rotate(cl, 10u);
    el = rotate(el + bitselect(bl, al, cl) + x5 + 0x8f1bbcdcu, (uint)6) + dl; bl = rotate(bl, 10u);
    dl = rotate(dl + bitselect(al, el, bl) + x6 + 0x8f1bbcdcu, (uint)5) + cl; al = rotate(al, 10u);
    cl = rotate(cl + bitselect(el, dl, al) + x2 + 0x8f1bbcdcu, (uint)12) + bl; el = rotate(el, 10u);
    bl = rotate(bl + (cl ^ (dl | ~el)) + x4 + 0xa953fd4eu, (uint)9) + al; dl = rotate(dl, 10u);
    al = rotate(al + (bl ^ (cl | ~dl)) + x0 + 0xa953fd4eu, (uint)15) + el; cl = rotate(cl, 10u);
    el = rotate(el + (al ^ (bl | ~cl)) + x5 + 0xa953fd4eu, (uint)5) + dl; bl = rotate(bl, 10u);
    dl = rotate(dl + (el ^ (al | ~bl)) + x9 + 0xa953fd4eu, (uint)11) + cl; al = rotate(al, 10u);
    cl = rotate(cl + (dl ^ (el | ~al)) + x7 + 0xa953fd4eu, (uint)6) + bl; el = rotate(el, 10u);
    bl = rotate(bl + (cl ^ (dl | ~el)) + x12 + 0xa953fd4eu, (uint)8) + al; dl = rotate(dl, 10u);
    al = rotate(al + (bl ^ (cl | ~dl)) + x2 + 0xa953fd4eu, (uint)13) + el; cl = rotate(cl, 10u);
    el = rotate(el + (al ^ (bl | ~cl)) + x10 + 0xa953fd4eu, (uint)12) + dl; bl = rotate(bl, 10u);
    dl = rotate(dl + (el ^ (al | ~bl)) + x14 + 0xa953fd4eu, (uint)5) + cl; al = rotate(al, 10u);
    cl = rotate(cl + (dl ^ (el | ~al)) + x1 + 0xa953fd4eu, (uint)12) + bl; el = rotate(el, 10u);
    bl = rotate(bl + (cl ^ (dl | ~el)) + x3 + 0xa953fd4eu, (uint)13) + al; dl = rotate(dl, 10u);
    al = rotate(al + (bl ^ (cl | ~dl)) + x8 + 0xa953fd4eu, (uint)14) + el; cl = rotate(cl, 10u);
    el = rotate(el + (al ^ (bl | ~cl)) + x11 + 0xa953fd4eu, (uint)11) + dl; bl = rotate(bl, 10u);
    dl = rotate(dl + (el ^ (al | ~bl)) + x6 + 0xa953fd4eu, (uint)8) + cl; al = rotate(al, 10u);
    cl = rotate(cl + (dl ^ (el | ~al)) + x15 + 0xa953fd4eu, (uint)5) + bl; el = rotate(el, 10u);
    bl = rotate(bl + (cl ^ (dl | ~el)) + x13 + 0xa953fd4eu, (uint)6) + al; dl = rotate(dl, 10u);
    ar = rotate(ar + (br ^ (cr | ~dr)) + x5 + 0x50a28be6u, (uint)8) + er; cr = rotate(cr, 10u);
    er = rotate(er + (ar ^ (br | ~cr)) + x14 + 0x50a28be6u, (uint)9) + dr; br = rotate(br, 10u);
    dr = rotate(dr + (er ^ (ar | ~br)) + x7 + 0x50a28be6u, (uint)9) + cr; ar = rotate(ar, 10u);
    cr = rotate(cr + (dr ^ (er | ~ar)) + x0 + 0x50a28be6u, (uint)11) + br; er = rotate(er, 10u);
    br = rotate(br + (cr ^ (dr | ~er)) + x9 + 0x50a28be6u, (uint)13) + ar; dr = rotate(dr, 10u);
    ar = rotate(ar + (br ^ (cr | ~dr)) + x2 + 0x50a28be6u, (uint)15) + er; cr = rotate(cr, 10u);
    er = rotate(er + (ar ^ (br | ~cr)) + x11 + 0x50a28be6u, (uint)15) + dr; br = rotate(br, 10u);
    dr = rotate(dr + (er ^ (ar | ~br)) + x4 + 0x50a28be6u, (uint)5) + cr; ar = rotate(ar, 10u);
    cr = rotate(cr + (dr ^ (er | ~ar)) + x13 + 0x50a28be6u, (uint)7) + br; er = rotate(er, 10u);
    br = rotate(br + (cr ^ (dr | ~er)) + x6 + 0x50a28be6u, (uint)7) + ar; dr = rotate(dr, 10u);
    ar = rotate(ar + (br ^ (cr | ~dr)) + x15 + 0x50a28be6u, (uint)8) + er; cr = rotate(cr, 10u);
    er = rotate(er + (ar ^ (br | ~cr)) + x8 + 0x50a28be6u, (uint)11) + dr; br = rotate(br, 10u);
    dr = rotate(dr + (er ^ (ar | ~br)) + x1 + 0x50a28be6u, (uint)14) + cr; ar = rotate(ar, 10u);
    cr = rotate(cr + (dr ^ (er | ~ar)) + x10 + 0x50a28be6u, (uint)14) + br; er = rotate(er, 10u);
    br = rotate(br + (cr ^ (dr | ~er)) + x3 + 0x50a28be6u, (uint)12) + ar; dr = rotate(dr, 10u);
    ar = rotate(ar + (br ^ (cr | ~dr)) + x12 + 0x50a28be6u, (uint)6) + er; cr = rotate(cr, 10u);
    er = rotate(er + bitselect(br, ar, cr) + x6 + 0x5c4dd124u, (uint)9) + dr; br = rotate(br, 10u);
    dr = rotate(dr + bitselect(ar, er, br) + x11 + 0x5c4dd124u, (uint)13) + cr; ar = rotate(ar, 10u);
    cr = rotate(cr + bitselect(er, dr, ar) + x3 + 0x5c4dd124u, (uint)15) + br; er = rotate(er, 10u);
    br = rotate(br + bitselect(dr, cr, er) + x7 + 0x5c4dd124u, (uint)7) + ar; dr = rotate(dr, 10u);
    ar = rotate(ar + bitselect(cr, br, dr) + x0 + 0x5c4dd124u, (uint)12) + er; cr = rotate(cr, 10u);
    er = rotate(er + bitselect(br, ar, cr) + x13 + 0x5c4dd124u, (uint)8) + dr; br = rotate(br, 10u);
    dr = rotate(dr + bitselect(ar, er, br) + x5 + 0x5c4dd124u, (uint)9) + cr; ar = rotate(ar, 10u);
    cr = rotate(cr + bitselect(er, dr, ar) + x10 + 0x5c4dd124u, (uint)11) + br; er = rotate(er, 10u);
    br = rotate(br + bitselect(dr, cr, er) + x14 + 0x5c4dd124u, (uint)7) + ar; dr = rotate(dr, 10u);
    ar = rotate(ar + bitselect(cr, br, dr) + x15 + 0x5c4dd124u, (uint)7) + er; cr = rotate(cr, 10u);
    er = rotate(er + bitselect(br, ar, cr) + x8 + 0x5c4dd124u, (uint)12) + dr; br = rotate(br, 10u);
    dr = rotate(dr + bitselect(ar, er, br) + x12 + 0x5c4dd124u, (uint)7) + cr; ar = rotate(ar, 10u);
    cr = rotate(cr + bitselect(er, dr, ar) + x4 + 0x5c4dd124u, (uint)6) + br; er = rotate(er, 10u);
    br = rotate(br + bitselect(dr, cr, er) + x9 + 0x5c4dd124u, (uint)15) + ar; dr = rotate(dr, 10u);
    ar = rotate(ar + bitselect(cr, br, dr) + x1 + 0x5c4dd124u, (uint)13) + er; cr = rotate(cr, 10u);
    er = rotate(er + bitselect(br, ar, cr) + x2 + 0x5c4dd124u, (uint)11) + dr; br = rotate(br, 10u);
    dr = rotate(dr + ((er | ~ar) ^ br) + x15 + 0x6d703ef3u, (uint)9) + cr; ar = rotate(ar, 10u);
    cr = rotate(cr + ((dr | ~er) ^ ar) + x5 + 0x6d703ef3u, (uint)7) + br; er = rotate(er, 10u);
    br = rotate(br + ((cr | ~dr) ^ er) + x1 + 0x6d703ef3u, (uint)15) + ar; dr = rotate(dr, 10u);
    ar = rotate(ar + ((br | ~cr) ^ dr) + x3 + 0x6d703ef3u, (uint)11) + er; cr = rotate(cr, 10u);
    er = rotate(er + ((ar | ~br) ^ cr) + x7 + 0x6d703ef3u, (uint)8) + dr; br = rotate(br, 10u);
    dr = rotate(dr + ((er | ~ar) ^ br) + x14 + 0x6d703ef3u, (uint)6) + cr; ar = rotate(ar, 10u);
    cr = rotate(cr + ((dr | ~er) ^ ar) + x6 + 0x6d703ef3u, (uint)6) + br; er = rotate(er, 10u);
    br = rotate(br + ((cr | ~dr) ^ er) + x9 + 0x6d703ef3u, (uint)14) + ar; dr = rotate(dr, 10u);
    ar = rotate(ar + ((br | ~cr) ^ dr) + x11 + 0x6d703ef3u, (uint)12) + er; cr = rotate(cr, 10u);
    er = rotate(er + ((ar | ~br) ^ cr) + x8 + 0x6d703ef3u, (uint)13) + dr; br = rotate(br, 10u);
    dr = rotate(dr + ((er | ~ar) ^ br) + x12 + 0x6d703ef3u, (uint)5) + cr; ar = rotate(ar, 10u);
    cr = rotate(cr + ((dr | ~er) ^ ar) + x2 + 0x6d703ef3u, (uint)14) + br; er = rotate(er, 10u);
    br = rotate(br + ((cr | ~dr) ^ er) + x10 + 0x6d703ef3u, (uint)13) + ar; dr = rotate(dr, 10u);
    ar = rotate(ar + ((br | ~cr) ^ dr) + x0 + 0x6d703ef3u, (uint)13) + er; cr = rotate(cr, 10u);
    er = rotate(er + ((ar | ~br) ^ cr) + x4 + 0x6d703ef3u, (uint)7) + dr; br = rotate(br, 10u);
    dr = rotate(dr + ((er | ~ar) ^ br) + x13 + 0x6d703ef3u, (uint)5) + cr; ar = rotate(ar, 10u);
    cr = rotate(cr + bitselect(ar, er, dr) + x8 + 0x7a6d76e9u, (uint)15) + br; er = rotate(er, 10u);
    br = rotate(br + bitselect(er, dr, cr) + x6 + 0x7a6d76e9u, (uint)5) + ar; dr = rotate(dr, 10u);
    ar = rotate(ar + bitselect(dr, cr, br) + x4 + 0x7a6d76e9u, (uint)8) + er; cr = rotate(cr, 10u);
    er = rotate(er + bitselect(cr, br, ar) + x1 + 0x7a6d76e9u, (uint)11) + dr; br = rotate(br, 10u);
    dr = rotate(dr + bitselect(br, ar, er) + x3 + 0x7a6d76e9u, (uint)14) + cr; ar = rotate(ar, 10u);
    cr = rotate(cr + bitselect(ar, er, dr) + x11 + 0x7a6d76e9u, (uint)14) + br; er = rotate(er, 10u);
    br = rotate(br + bitselect(er, dr, cr) + x15 + 0x7a6d76e9u, (uint)6) + ar; dr = rotate(dr, 10u);
    ar = rotate(ar + bitselect(dr, cr, br) + x0 + 0x7a6d76e9u, (uint)14) + er; cr = rotate(cr, 10u);
    er = rotate(er + bitselect(cr, br, ar) + x5 + 0x7a6d76e9u, (uint)6) + dr; br = rotate(br, 10u);
    dr = rotate(dr + bitselect(br, ar, er) + x12 + 0x7a6d76e9u, (uint)9) + cr; ar = rotate(ar, 10u);
    cr = rotate(cr + bitselect(ar, er, dr) + x2 + 0x7a6d76e9u, (uint)12) + br; er = rotate(er, 10u);
    br = rotate(br + bitselect(er, dr, cr) + x13 + 0x7a6d76e9u, (uint)9) + ar; dr = rotate(dr, 10u);
    ar = rotate(ar + bitselect(dr, cr, br) + x9 + 0x7a6d76e9u, (uint)12) + er; cr = rotate(cr, 10u);
    er = rotate(er + bitselect(cr, br, ar) + x7 + 0x7a6d76e9u, (uint)5) + dr; br = rotate(br, 10u);
    dr = rotate(dr + bitselect(br, ar, er) + x10 + 0x7a6d76e9u, (uint)15) + cr; ar = rotate(ar, 10u);
    cr = rotate(cr + bitselect(ar, er, dr) + x14 + 0x7a6d76e9u, (uint)8) + br; er = rotate(er, 10u);
    br = rotate(br + (cr ^ dr ^ er) + x12 + 0x00000000u, (uint)8) + ar; dr = rotate(dr, 10u);
    ar = rotate(ar + (br ^ cr ^ dr) + x15 + 0x00000000u, (uint)5) + er; cr = rotate(cr, 10u);
    er = rotate(er + (ar ^ br ^ cr) + x10 + 0x00000000u, (uint)12) + dr; br = rotate(br, 10u);
    dr = rotate(dr + (er ^ ar ^ br) + x4 + 0x00000000u, (uint)9) + cr; ar = rotate(ar, 10u);
    cr = rotate(cr + (dr ^ er ^ ar) + x1 + 0x00000000u, (uint)12) + br; er = rotate(er, 10u);
    br = rotate(br + (cr ^ dr ^ er) + x5 + 0x00000000u, (uint)5) + ar; dr = rotate(dr, 10u);
    ar = rotate(ar + (br ^ cr ^ dr) + x8 + 0x00000000u, (uint)14) + er; cr = rotate(cr, 10u);
    er = rotate(er + (ar ^ br ^ cr) + x7 + 0x00000000u, (uint)6) + dr; br = rotate(br, 10u);
    dr = rotate(dr + (er ^ ar ^ br) + x6 + 0x00000000u, (uint)8) + cr; ar = rotate(ar, 10u);
    cr = rotate(cr + (dr ^ er ^ ar) + x2 + 0x00000000u, (uint)13) + br; er = rotate(er, 10u);
    br = rotate(br + (cr ^ dr ^ er) + x13 + 0x00000000u, (uint)6) + ar; dr = rotate(dr, 10u);
    ar = rotate(ar + (br ^ cr ^ dr) + x14 + 0x00000000u, (uint)5) + er; cr = rotate(cr, 10u);
    er = rotate(er + (ar ^ br ^ cr) + x0 + 0x00000000u, (uint)15) + dr; br = rotate(br, 10u);
    dr = rotate(dr + (er ^ ar ^ br) + x3 + 0x00000000u, (uint)13) + cr; ar = rotate(ar, 10u);
    cr = rotate(cr + (dr ^ er ^ ar) + x9 + 0x00000000u, (uint)11) + br; er = rotate(er, 10u);
    br = rotate(br + (cr ^ dr ^ er) + x11 + 0x00000000u, (uint)11) + ar; dr = rotate(dr, 10u);
    out[0] = 0xEFCDAB89u + cl + dr;
    out[1] = 0x98BADCFEu + dl + er;
    out[2] = 0x10325476u + el + ar;
    out[3] = 0xC3D2E1F0u + al + br;
    out[4] = 0x67452301u + bl + cr;
}

// hash160 = RIPEMD160(SHA256(02|03 || x)); result as five LE words so the compare
// against the target needs no byte shuffling.
inline void hash160_from_affine(const fe *x, uint oddY, uint out[5]) {
    uint sh[8];
    sha256_pubkey(x, oddY, sh);
    ripemd160_sha(sh, out);
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// One work-item per key: hash160 of n big-endian private keys (self-test helper).
__kernel void k_hash160_batch(__global const uchar *keys, uint n, __global uchar *out20) {
    uint idx = get_global_id(0);
    if (idx >= n) return;
    uint k[8];
    for (int i = 0; i < 8; i++) {               // BE bytes -> LE limbs
        uint o = idx * 32u + (uint)(7 - i) * 4u;
        k[i] = ((uint)keys[o] << 24) | ((uint)keys[o + 1] << 16) |
               ((uint)keys[o + 2] << 8) | (uint)keys[o + 3];
    }
    ECPoint p;
    scalar_mul_base(k, &p);
    fe zinv, zinv2, zinv3, x, y;
    fe_inv(&p.Z, &zinv);
    fe_sqr(&zinv, &zinv2);
    fe_mul(&zinv2, &zinv, &zinv3);
    fe_mul(&p.X, &zinv2, &x);
    fe_mul(&p.Y, &zinv3, &y);
    uint h[5];
    hash160_from_affine(&x, y.v[0] & 1u, h);
    for (int i = 0; i < 5; i++) {
        out20[idx * 20u + i * 4u]     = (uchar)(h[i]);
        out20[idx * 20u + i * 4u + 1] = (uchar)(h[i] >> 8);
        out20[idx * 20u + i * 4u + 2] = (uchar)(h[i] >> 16);
        out20[idx * 20u + i * 4u + 3] = (uchar)(h[i] >> 24);
    }
}

// Seeds one affine point per walk from its starting scalar (8 LE limbs per walk).
// Per-walk state is stored limb-major: buf[limb * n + walk].
__kernel void k_seed(__global const uint *seeds, __global uint *pxb,
                     __global uint *pyb, uint n) {
    uint tid = get_global_id(0);
    if (tid >= n) return;
    uint k[8];
    for (int l = 0; l < 8; l++) k[l] = seeds[tid * 8u + l];
    ECPoint p;
    scalar_mul_base(k, &p);
    fe zinv, zinv2, zinv3, x, y;
    fe_inv(&p.Z, &zinv);
    fe_sqr(&zinv, &zinv2);
    fe_mul(&zinv2, &zinv, &zinv3);
    fe_mul(&p.X, &zinv2, &x);
    fe_mul(&p.Y, &zinv3, &y);
    for (int l = 0; l < 8; l++) {
        pxb[l * n + tid] = x.v[l];
        pyb[l * n + tid] = y.v[l];
    }
}

// R = P + Q in affine coordinates given inv = 1/(Px - Qx): three multiplies.
inline void add_with_inv(const fe *px, const fe *py, const fe *qx, const fe *qy,
                         const fe *inv, fe *rx, fe *ry) {
    fe dy, lam, t;
    fe_sub(py, qy, &dy);
    fe_mul(&dy, inv, &lam);
    fe_sqr(&lam, &t);
    fe_sub(&t, px, &t);
    fe_sub(&t, qx, rx);          // x3 = lambda^2 - Px - Qx
    fe_sub(px, rx, &t);
    fe_mul(&lam, &t, ry);
    fe_sub(ry, py, ry);          // y3 = lambda*(Px - x3) - Py
}

// found[0] = flag, found[1] = walk, found[2..3] = signed offset (lo, hi).
inline void check_point(const fe *x, const fe *y, uint walk, long off,
                        __global volatile uint *found, __constant uint *target) {
    uint h[5];
    hash160_from_affine(x, y->v[0] & 1u, h);
    if (h[0] == target[0] && h[1] == target[1] && h[2] == target[2] &&
        h[3] == target[3] && h[4] == target[4]) {
        if (atomic_cmpxchg(found, 0u, 1u) == 0u) {
            ulong o = (ulong)off;
            found[1] = walk;
            found[2] = (uint)o;
            found[3] = (uint)(o >> 32);
        }
    }
}

#define LOAD_GTAB_X(dst, idx) \
    _Pragma("unroll") for (int _l = 0; _l < 8; _l++) (dst).v[_l] = gtab[(idx) * 16 + _l];
#define LOAD_GTAB_Y(dst, idx) \
    _Pragma("unroll") for (int _l = 0; _l < 8; _l++) (dst).v[_l] = gtab[(idx) * 16 + 8 + _l];
#define PFX_STORE(i, src) \
    _Pragma("unroll") for (int _l = 0; _l < 8; _l++) prefix[(((uint)(i)) * 8u + _l) * n_walks + tid] = (src).v[_l];
#define PFX_LOAD(dst, i) \
    _Pragma("unroll") for (int _l = 0; _l < 8; _l++) (dst).v[_l] = prefix[(((uint)(i)) * 8u + _l) * n_walks + tid];

// One work-item per walk.  Each round covers the GRP_KEYS keys centred on the walk's
// current point P (P, and P +/- i*G for i = 1..GRP_HALF) with ONE field inversion
// (Montgomery batch inversion; P+iG and P-iG share the denominator Px - x(iG)),
// then jumps the centre forward by GRP_KEYS so rounds tile the key space exactly.
//
// gtab: GRP_HALF+1 affine points, 16 uints each (x[8], y[8]): (i+1)*G for i < GRP_HALF,
//       and the jump point GRP_KEYS*G in the last slot.
// prefix: scratch, (GRP_HALF+1) * 8 * n_walks uints.
__kernel void k_step(__global uint *pxb, __global uint *pyb,
                     __constant uint *gtab, __global uint *prefix,
                     __global volatile uint *found, __constant uint *target,
                     uint n_walks, ulong rounds, ulong round_base) {
    uint tid = get_global_id(0);
    if (tid >= n_walks) return;

    fe px, py;
    for (int l = 0; l < 8; l++) {
        px.v[l] = pxb[l * n_walks + tid];
        py.v[l] = pyb[l * n_walks + tid];
    }

    for (ulong r = 0; r < rounds; r++) {
        if (found[0]) break;
        long centre = (long)((round_base + r) * (ulong)GRP_KEYS);

        check_point(&px, &py, tid, centre, found, target);

        // Forward pass: acc becomes the product of all denominators (Px - x(iG)).
        fe acc;
        fe_set_u32(&acc, 1u);
#pragma nounroll
        for (int i = 0; i <= GRP_HALF; i++) {
            fe gx, d;
            LOAD_GTAB_X(gx, i)
            fe_sub(&px, &gx, &d);
            PFX_STORE(i, acc)
            if (!fe_is_zero(&d)) {      // d == 0 cannot happen for puzzle keys; guard anyway
                fe t;
                fe_mul(&acc, &d, &t);
                fe_copy(&acc, &t);
            }
        }
        fe accinv;
        fe_inv(&acc, &accinv);

        // Backward pass: peel denominators off in reverse, one +/- pair per entry.
        fe nx, ny;
        fe_copy(&nx, &px);
        fe_copy(&ny, &py);
        {   // jump entry first; the new centre is held aside until the round is done
            fe gx, gy, d;
            LOAD_GTAB_X(gx, GRP_HALF)
            LOAD_GTAB_Y(gy, GRP_HALF)
            fe_sub(&px, &gx, &d);
            if (!fe_is_zero(&d)) {
                fe inv, t, pf;
                PFX_LOAD(pf, GRP_HALF)
                fe_mul(&accinv, &pf, &inv);
                fe_mul(&accinv, &d, &t);
                fe_copy(&accinv, &t);
                add_with_inv(&px, &py, &gx, &gy, &inv, &nx, &ny);
            }
        }
#pragma nounroll
        for (int i = GRP_HALF - 1; i >= 0; i--) {
            fe gx, gy, d;
            LOAD_GTAB_X(gx, i)
            LOAD_GTAB_Y(gy, i)
            fe_sub(&px, &gx, &d);
            if (fe_is_zero(&d)) continue;

            fe inv, t, pf;
            PFX_LOAD(pf, i)
            fe_mul(&accinv, &pf, &inv);         // inv = 1 / (Px - x(iG))
            fe_mul(&accinv, &d, &t);            // peel it off the product
            fe_copy(&accinv, &t);

            fe ax, ay;
            add_with_inv(&px, &py, &gx, &gy, &inv, &ax, &ay);
            check_point(&ax, &ay, tid, centre + (long)(i + 1), found, target);

            fe ngy, sx, sy;                     // -Q shares Q's x: same inverse
            fe_neg(&gy, &ngy);
            add_with_inv(&px, &py, &gx, &ngy, &inv, &sx, &sy);
            check_point(&sx, &sy, tid, centre - (long)(i + 1), found, target);
        }

        fe_copy(&px, &nx);
        fe_copy(&py, &ny);
    }

    for (int l = 0; l < 8; l++) {
        pxb[l * n_walks + tid] = px.v[l];
        pyb[l * n_walks + tid] = py.v[l];
    }
}
