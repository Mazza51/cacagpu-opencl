#!/usr/bin/env python3
"""Generates the straight-line OpenCL code for SHA-256 and RIPEMD-160.

Everything is emitted with literal constants and renamed registers (no array
indexing, no table lookups, no loops), so the OpenCL compiler never has to
unroll or constant-fold anything to get optimal code on GCN.

Usage:  python tools/gen_hashes.py secp256k1.cl.in secp256k1.cl
"""
import sys

SHA_K = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
    0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]

RL = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
      7,4,13,1,10,6,15,3,12,0,9,5,2,14,11,8,
      3,10,14,4,9,15,8,1,2,7,0,6,13,11,5,12,
      1,9,11,10,0,8,12,4,13,3,7,15,14,5,6,2,
      4,0,5,9,7,12,2,10,14,1,3,8,11,6,15,13]
RR = [5,14,7,0,9,2,11,4,13,6,15,8,1,10,3,12,
      6,11,3,7,0,13,5,10,14,15,8,12,4,9,1,2,
      15,5,1,3,7,14,6,9,11,8,12,2,10,0,4,13,
      8,6,4,1,3,11,15,0,5,12,2,13,9,7,10,14,
      12,15,10,4,1,5,8,7,6,2,13,14,0,3,9,11]
SL = [11,14,15,12,5,8,7,9,11,13,14,15,6,7,9,8,
      7,6,8,13,11,9,7,15,7,12,15,9,11,7,13,12,
      11,13,6,7,14,9,13,15,14,8,13,6,5,12,7,5,
      11,12,14,15,14,15,9,8,9,14,5,6,8,6,5,12,
      9,15,5,11,6,8,13,12,5,12,13,14,11,8,5,6]
SR = [8,9,9,11,13,15,15,5,7,7,8,11,14,14,12,6,
      9,13,15,7,12,8,9,11,7,7,12,7,6,15,13,11,
      9,7,15,11,8,6,6,14,12,13,5,14,13,13,7,5,
      15,5,8,11,14,14,6,14,6,9,12,9,12,5,15,8,
      8,5,12,9,12,5,14,6,8,13,6,5,15,13,11,11]
KL = [0x00000000, 0x5A827999, 0x6ED9EBA1, 0x8F1BBCDC, 0xA953FD4E]
KR = [0x50A28BE6, 0x5C4DD124, 0x6D703EF3, 0x7A6D76E9, 0x00000000]


def gen_sha256():
    """SHA-256 of the 33-byte compressed pubkey (one block).

    Inputs: fe *px (8 little-endian 32-bit limbs), int oddY.  Output: st[8].
    """
    o = []
    o.append("inline void sha256_pubkey(const fe *px, uint oddY, uint st[8]) {")
    o.append("    // x as eight big-endian words, X0 most significant.")
    for i in range(8):
        o.append(f"    const uint X{i} = px->v[{7 - i}];")
    o.append("    uint w0 = ((oddY ? 0x03u : 0x02u) << 24) | (X0 >> 8);")
    for i in range(1, 8):
        o.append(f"    uint w{i} = (X{i - 1} << 24) | (X{i} >> 8);")
    o.append("    uint w8 = (X7 << 24) | 0x00800000u;")
    for i in range(9, 15):
        o.append(f"    uint w{i} = 0u;")
    o.append("    uint w15 = 0x00000108u;")
    names = list("abcdefgh")
    init = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
            0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]
    for n, v in zip(names, init):
        o.append(f"    uint {n} = 0x{v:08x}u;")
    o.append("    uint t1, t2;")
    v = names[:]
    for i in range(64):
        a, b, c, d, e, f, g, h = v
        if i >= 16:
            o.append(f"    w{i & 15} += SIG0(w{(i + 1) & 15}) + w{(i + 9) & 15} + SIG1(w{(i + 14) & 15});")
        o.append(f"    t1 = {h} + EP1({e}) + CHF({e},{f},{g}) + 0x{SHA_K[i]:08x}u + w{i & 15};")
        o.append(f"    t2 = EP0({a}) + MAJF({a},{b},{c});")
        o.append(f"    {d} += t1; {h} = t1 + t2;")
        v = [h, a, b, c, d, e, f, g]
    # 64 % 8 == 0 -> roles are back to a..h
    for n, i0 in zip("abcdefgh", init):
        pass
    for idx, (n, i0) in enumerate(zip(names, init)):
        o.append(f"    st[{idx}] = 0x{i0:08x}u + {n};")
    o.append("}")
    return "\n".join(o)


def rmd_f(rnd, x, y, z):
    if rnd == 0:
        return f"({x} ^ {y} ^ {z})"
    if rnd == 1:
        return f"bitselect({z}, {y}, {x})"          # (x&y)|(~x&z)
    if rnd == 2:
        return f"(({x} | ~{y}) ^ {z})"
    if rnd == 3:
        return f"bitselect({y}, {x}, {z})"          # (x&z)|(y&~z)
    return f"({x} ^ ({y} | ~{z}))"


def gen_ripemd():
    """RIPEMD-160 of a 32-byte SHA-256 digest (one block). Output: out[5] LE words."""
    o = []
    o.append("inline void ripemd160_sha(const uint sh[8], uint out[5]) {")
    for i in range(8):
        o.append(f"    const uint x{i} = BSWAP32(sh[{i}]);")
    o.append("    const uint x8 = 0x00000080u;")
    for i in range(9, 14):
        o.append(f"    const uint x{i} = 0u;")
    o.append("    const uint x14 = 0x00000100u;")
    o.append("    const uint x15 = 0u;")
    init = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0]
    for side in "lr":
        for n, val in zip("abcde", init):
            o.append(f"    uint {n}{side} = 0x{val:08x}u;")
    # Left half (roles rotate (a,b,c,d,e) -> (e,a,b,c,d) every step).
    for side, R, S, K, fr in (("l", RL, SL, KL, lambda r: r),
                              ("r", RR, SR, KR, lambda r: 4 - r)):
        v = [f"{n}{side}" for n in "abcde"]
        for j in range(80):
            rnd = j // 16
            a, b, c, d, e = v
            f = rmd_f(fr(rnd), b, c, d)
            o.append(f"    {a} = rotate({a} + {f} + x{R[j]} + 0x{K[rnd]:08x}u, (uint){S[j]}) + {e};"
                     f" {c} = rotate({c}, 10u);")
            v = [e, a, b, c, d]
        # 80 % 5 == 0 -> roles are back to a..e
    o.append("    out[0] = 0xEFCDAB89u + cl + dr;")
    o.append("    out[1] = 0x98BADCFEu + dl + er;")
    o.append("    out[2] = 0x10325476u + el + ar;")
    o.append("    out[3] = 0xC3D2E1F0u + al + br;")
    o.append("    out[4] = 0x67452301u + bl + cr;")
    o.append("}")
    return "\n".join(o)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    text = open(src, encoding="utf-8").read()
    text = text.replace("/*@@SHA256@@*/", gen_sha256())
    text = text.replace("/*@@RIPEMD160@@*/", gen_ripemd())
    assert "@@" not in text
    open(dst, "w", encoding="utf-8", newline="\n").write(text)


if __name__ == "__main__":
    main()
