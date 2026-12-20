#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bitcoin Puzzle finder em OpenCL (AMD RX 580 e outras GPUs OpenCL).

Porte do projeto lmajowka/cacagpu (CUDA + Go) para OpenCL + Python.
Mesmo algoritmo: caminhadas aleatorias ("walks"), grupo de 2*GRP_HALF+1 chaves por
rodada, uma inversao em lote por rodada, simetria +/-.  Cada chave candidata e
comparada pelo hash160 da chave publica comprimida.

Uso rapido:
    python puzzle_amd.py --list              # lista as GPUs OpenCL
    python puzzle_amd.py --selftest          # valida o kernel contra a CPU
    python puzzle_amd.py --wallet 71 --bench # mede Mkeys/s sem procurar
    python puzzle_amd.py --wallet 71         # procura de verdade
"""
import argparse
import collections
import hashlib
import json
import os
import re
import secrets
import sys
import time

import numpy as np
import pyopencl as cl

HERE = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------
# Cores ANSI (ativa no cmd/PowerShell do Windows 10+)
# --------------------------------------------------------------------------
if os.name == "nt":
    os.system("")
RED, GREEN, YELLOW, BLUE, CYAN = "\033[31m", "\033[32m", "\033[33m", "\033[34m", "\033[36m"
BOLD, RESET = "\033[1m", "\033[0m"

# --------------------------------------------------------------------------
# Referencia em CPU (Python puro): secp256k1 + hash160.  Usada para gerar a
# tabela de multiplos de G, para o autoteste e para confirmar a chave achada.
# --------------------------------------------------------------------------
P = 2**256 - 2**32 - 977
GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
G = (GX, GY)


def pt_add(p, q):
    if p is None:
        return q
    if q is None:
        return p
    if p[0] == q[0]:
        if (p[1] + q[1]) % P == 0:
            return None
        lam = 3 * p[0] * p[0] * pow(2 * p[1], -1, P) % P
    else:
        lam = (q[1] - p[1]) * pow(q[0] - p[0], -1, P) % P
    x = (lam * lam - p[0] - q[0]) % P
    return (x, (lam * (p[0] - x) - p[1]) % P)


def pt_mul(k, pt=G):
    r = None
    while k:
        if k & 1:
            r = pt_add(r, pt)
        pt = pt_add(pt, pt)
        k >>= 1
    return r


_RL = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15, 7,4,13,1,10,6,15,3,12,0,9,5,2,14,11,8,
       3,10,14,4,9,15,8,1,2,7,0,6,13,11,5,12, 1,9,11,10,0,8,12,4,13,3,7,15,14,5,6,2,
       4,0,5,9,7,12,2,10,14,1,3,8,11,6,15,13]
_RR = [5,14,7,0,9,2,11,4,13,6,15,8,1,10,3,12, 6,11,3,7,0,13,5,10,14,15,8,12,4,9,1,2,
       15,5,1,3,7,14,6,9,11,8,12,2,10,0,4,13, 8,6,4,1,3,11,15,0,5,12,2,13,9,7,10,14,
       12,15,10,4,1,5,8,7,6,2,13,14,0,3,9,11]
_SL = [11,14,15,12,5,8,7,9,11,13,14,15,6,7,9,8, 7,6,8,13,11,9,7,15,7,12,15,9,11,7,13,12,
       11,13,6,7,14,9,13,15,14,8,13,6,5,12,7,5, 11,12,14,15,14,15,9,8,9,14,5,6,8,6,5,12,
       9,15,5,11,6,8,13,12,5,12,13,14,11,8,5,6]
_SR = [8,9,9,11,13,15,15,5,7,7,8,11,14,14,12,6, 9,13,15,7,12,8,9,11,7,7,12,7,6,15,13,11,
       9,7,15,11,8,6,6,14,12,13,5,14,13,13,7,5, 15,5,8,11,14,14,6,14,6,9,12,9,12,5,15,8,
       8,5,12,9,12,5,14,6,8,13,6,5,15,13,11,11]
_KL = [0x00000000, 0x5A827999, 0x6ED9EBA1, 0x8F1BBCDC, 0xA953FD4E]
_KR = [0x50A28BE6, 0x5C4DD124, 0x6D703EF3, 0x7A6D76E9, 0x00000000]


def _ripemd160_py(data):
    """RIPEMD-160 em Python puro (o hashlib do Windows muitas vezes nao tem)."""
    M = 0xFFFFFFFF

    def rol(x, n):
        return ((x << n) | (x >> (32 - n))) & M

    def f(j, x, y, z):
        if j == 0: return x ^ y ^ z
        if j == 1: return (x & y) | (~x & M & z)
        if j == 2: return (x | (~y & M)) ^ z
        if j == 3: return (x & z) | (y & (~z & M))
        return x ^ (y | (~z & M))

    msg = bytearray(data) + b"\x80"
    while len(msg) % 64 != 56:
        msg += b"\x00"
    msg += (len(data) * 8).to_bytes(8, "little")
    h = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0]
    for off in range(0, len(msg), 64):
        X = [int.from_bytes(msg[off + 4 * i: off + 4 * i + 4], "little") for i in range(16)]
        al, bl, cl_, dl, el = h
        ar, br, cr, dr, er = h
        for j in range(80):
            r = j // 16
            t = (rol((al + f(r, bl, cl_, dl) + X[_RL[j]] + _KL[r]) & M, _SL[j]) + el) & M
            al, el, dl, cl_, bl = el, dl, rol(cl_, 10), bl, t
            t = (rol((ar + f(4 - r, br, cr, dr) + X[_RR[j]] + _KR[r]) & M, _SR[j]) + er) & M
            ar, er, dr, cr, br = er, dr, rol(cr, 10), br, t
        t = (h[1] + cl_ + dr) & M
        h[1] = (h[2] + dl + er) & M
        h[2] = (h[3] + el + ar) & M
        h[3] = (h[4] + al + br) & M
        h[4] = (h[0] + bl + cr) & M
        h[0] = t
    return b"".join(x.to_bytes(4, "little") for x in h)


def ripemd160(data):
    try:
        return hashlib.new("ripemd160", data).digest()
    except (ValueError, TypeError):
        return _ripemd160_py(data)


def hash160_of_key(k):
    x, y = pt_mul(k)
    pub = bytes([2 + (y & 1)]) + x.to_bytes(32, "big")
    return ripemd160(hashlib.sha256(pub).digest())


# --------------------------------------------------------------------------
# Dados do puzzle
# --------------------------------------------------------------------------
def load_wallet(num):
    with open(os.path.join(HERE, "data", "hash160s.json"), encoding="utf-8") as f:
        h160 = json.load(f)["hash160s"]
    with open(os.path.join(HERE, "data", "ranges.json"), encoding="utf-8") as f:
        ranges = json.load(f)["ranges"]
    i = num - 1
    return bytes.fromhex(h160[i]), int(ranges[i]["min"], 16), int(ranges[i]["max"], 16)


# --------------------------------------------------------------------------
# OpenCL
# --------------------------------------------------------------------------
def list_devices():
    out = []
    for p in cl.get_platforms():
        for d in p.get_devices():
            out.append((p, d))
    return out


def pick_device(args):
    devs = list_devices()
    if not devs:
        sys.exit(f"{RED}Nenhum dispositivo OpenCL encontrado. Instale/atualize o driver AMD Adrenalin.{RESET}")
    if args.device is not None:
        return devs[args.device]
    gpus = [x for x in devs if x[1].type & cl.device_type.GPU]
    if gpus:
        amd = [x for x in gpus if any(s in (x[0].name + x[1].name).lower() for s in ("amd", "radeon", "advanced micro"))]
        return (amd or gpus)[0]
    if args.allow_cpu:
        return devs[0]
    sys.exit(f"{RED}Nenhuma GPU OpenCL encontrada (use --list; --allow-cpu so serve para testes).{RESET}")


class Searcher:
    """Estado da busca na GPU: um ponto afim por walk + tabela de multiplos de G."""

    def __init__(self, ctx, queue, prg, n_walks, grp_half, local_size):
        self.ctx, self.queue, self.prg = ctx, queue, prg
        self.n, self.H, self.local = n_walks, grp_half, local_size
        self.keys_per_round = 2 * grp_half + 1
        mf = cl.mem_flags
        self.pxb = cl.Buffer(ctx, mf.READ_WRITE, n_walks * 8 * 4)
        self.pyb = cl.Buffer(ctx, mf.READ_WRITE, n_walks * 8 * 4)
        self.prefix = cl.Buffer(ctx, mf.READ_WRITE, (grp_half + 1) * 8 * n_walks * 4)
        self.found_buf = cl.Buffer(ctx, mf.READ_WRITE, 4 * 4)
        self.target_buf = cl.Buffer(ctx, mf.READ_ONLY, 5 * 4)
        self.gtab_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=self._build_gtab())
        self.seeds = []
        self.round_base = 0
        # kernels (cada um criado uma vez, evita a Warning de "retrieving kernel" repetida)
        self.k_seed = cl.Kernel(prg, "k_seed")
        self.k_step = cl.Kernel(prg, "k_step")

    def _build_gtab(self):
        """gtab[i] = (i+1)*G para i < GRP_HALF; ultima entrada = salto GRP_KEYS*G."""
        pts, acc = [], G
        for _ in range(self.H):
            pts.append(acc)
            acc = pt_add(acc, G)
        pts.append(pt_mul(self.keys_per_round))
        raw = b"".join(x.to_bytes(32, "little") + y.to_bytes(32, "little") for x, y in pts)
        return np.frombuffer(raw, dtype=np.uint32).copy()

    def set_target(self, target20):
        w = np.frombuffer(target20, dtype="<u4").copy()
        cl.enqueue_copy(self.queue, self.target_buf, w)
        self.queue.finish()

    def seed(self, seeds):
        """Define o ponto inicial de cada walk (inteiros Python) e zera o estado."""
        assert len(seeds) == self.n
        self.seeds = list(seeds)
        raw = b"".join(s.to_bytes(32, "little") for s in seeds)
        d_seeds = cl.Buffer(self.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                            hostbuf=np.frombuffer(raw, dtype=np.uint32).copy())
        self.k_seed.set_args(d_seeds, self.pxb, self.pyb, np.uint32(self.n))
        chunk = max(self.local, (4096 // self.local) * self.local)   # launches curtos (TDR)
        for off in range(0, self.n, chunk):
            size = min(chunk, self.n - off)
            cl.enqueue_nd_range_kernel(self.queue, self.k_seed, (size,), (self.local,),
                                       global_work_offset=(off,))
            self.queue.finish()
        d_seeds.release()
        self.round_base = 0
        self.clear_found()

    def clear_found(self):
        cl.enqueue_copy(self.queue, self.found_buf, np.zeros(4, dtype=np.uint32))
        self.queue.finish()

    def run(self, rounds):
        """Avanca todos os walks `rounds` rodadas.  Retorna a chave achada (int) ou None."""
        self.k_step.set_args(self.pxb, self.pyb, self.gtab_buf, self.prefix, self.found_buf,
                             self.target_buf, np.uint32(self.n), np.uint64(rounds),
                             np.uint64(self.round_base))
        cl.enqueue_nd_range_kernel(self.queue, self.k_step, (self.n,), (self.local,))
        self.queue.finish()
        self.round_base += rounds
        f = np.zeros(4, dtype=np.uint32)
        cl.enqueue_copy(self.queue, f, self.found_buf)
        self.queue.finish()
        if not f[0]:
            return None
        walk = int(f[1])
        off = int(f[2]) | (int(f[3]) << 32)
        if off >= 1 << 63:
            off -= 1 << 64
        if walk >= self.n:
            return None
        return self.seeds[walk] + off

    def release(self):
        for b in (self.pxb, self.pyb, self.prefix, self.found_buf, self.target_buf, self.gtab_buf):
            b.release()


def build_program(ctx, grp_half):
    src = open(os.path.join(HERE, "secp256k1.cl"), encoding="utf-8").read()
    try:
        return cl.Program(ctx, src).build(options=[f"-D GRP_HALF={grp_half}"])
    except cl.RuntimeError as e:
        print(f"{RED}Falha ao compilar o kernel OpenCL:{RESET}\n{e}")
        sys.exit(1)


# --------------------------------------------------------------------------
# Autotestes
# --------------------------------------------------------------------------
def selftest(ctx, queue, prg, grp_half, local_size, full):
    ok = True

    # 1) hash160 em GPU == referencia em CPU
    keys = [1, 2, 3, 0xDEADBEEF, 0x1FFFFFFFFFFFFFFFFF, 2**70 + 12345, 2**255 + 987654321,
            0x7B0C9F2A5D3E1148A6B3C0D2E4F5061728394A5B6C7D8E9FA0B1C2D3E4F50617]
    keys += [secrets.randbelow(2**256 - 2**129) + 1 for _ in range(8 if full else 2)]
    raw = b"".join(k.to_bytes(32, "big") for k in keys)
    d_keys = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                       hostbuf=np.frombuffer(raw, dtype=np.uint8).copy())
    d_out = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, len(keys) * 20)
    k = cl.Kernel(prg, "k_hash160_batch")
    k.set_args(d_keys, np.uint32(len(keys)), d_out)
    cl.enqueue_nd_range_kernel(queue, k, (len(keys),), None)
    out = np.zeros(len(keys) * 20, dtype=np.uint8)
    cl.enqueue_copy(queue, out, d_out)
    queue.finish()
    bad = 0
    for i, key in enumerate(keys):
        if bytes(out[i * 20:(i + 1) * 20]) != hash160_of_key(key):
            bad += 1
    print(f"  hash160 GPU vs CPU: {len(keys) - bad}/{len(keys)} corretos")
    ok &= bad == 0

    # 2) a busca encontra cada chave do grupo, inclusive nas bordas e na rodada seguinte
    n = local_size
    s = Searcher(ctx, queue, prg, n, grp_half, local_size)
    kpr = s.keys_per_round
    H = grp_half
    if full and H <= 16:
        offsets = list(range(-H, H + 1))
    else:
        offsets = sorted({-H, -H + 1, -1, 0, 1, H - 1, H} | {secrets.randbelow(2 * H + 1) - H for _ in range(4 if full else 0)})
    cases = [(0, o) for o in offsets] + [(1, o) for o in (offsets if full else [-H, 0, H])]
    if full:
        cases += [(2, -H), (2, 0), (2, H)]
    if not full:
        cases = [(0, -H), (0, 0), (0, H), (1, -H), (1, H)]
    miss = 0
    for rnd, off in cases:
        seeds = [secrets.randbelow(2**69) + 2**69 for _ in range(n)]
        w = secrets.randbelow(n)
        want = seeds[w] + rnd * kpr + off
        s.seed(seeds)
        s.set_target(hash160_of_key(want))
        got = s.run(rnd + 1)
        if got != want:
            miss += 1
            print(f"  {RED}FALHA: rodada {rnd}, offset {off:+d}: esperado {want:x}, obtido "
                  f"{'nada' if got is None else format(got, 'x')}{RESET}")
    print(f"  cobertura da busca (GRP_HALF={H}): {len(cases) - miss}/{len(cases)} casos achados")
    ok &= miss == 0

    # 3) alvo inexistente nao pode dar falso positivo
    s.seed([secrets.randbelow(2**69) + 2**69 for _ in range(n)])
    s.set_target(bytes(20))
    fp = s.run(1)
    print(f"  falso positivo com alvo inexistente: {'SIM (ERRO)' if fp is not None else 'nao'}")
    ok &= fp is None
    s.release()
    return ok


# --------------------------------------------------------------------------
# Programa principal
# --------------------------------------------------------------------------
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def fmt_int(n):
    """Inteiro com separador de milhar brasileiro: 4.286.595.041"""
    return f"{n:,}".replace(",", ".")


def fmt_eta(sec):
    if sec == float("inf") or sec != sec:
        return "--"
    sec = int(sec)
    d, r = divmod(sec, 86400)
    hh, r = divmod(r, 3600)
    m, s = divmod(r, 60)
    if d:
        return f"{d}d {hh:02d}h{m:02d}m"
    if hh:
        return f"{hh}h{m:02d}m{s:02d}s"
    return f"{m}m{s:02d}s"


class StatusLine:
    """Uma unica linha de progresso, reescrita no lugar com \\r."""

    def __init__(self):
        self.width = 0

    def update(self, text):
        vis = len(_ANSI.sub("", text))
        sys.stdout.write("\r" + text + " " * max(0, self.width - vis))
        sys.stdout.flush()
        self.width = vis

    def end(self):
        """Termina a linha de progresso (chame antes de imprimir qualquer outra coisa)."""
        if self.width:
            sys.stdout.write("\n")
            sys.stdout.flush()
            self.width = 0



def fmt_rate(r):
    return f"{r / 1e6:.2f}"


def main():
    ap = argparse.ArgumentParser(description="Bitcoin Puzzle finder (OpenCL / AMD)")
    ap.add_argument("--list", action="store_true", help="lista dispositivos OpenCL e sai")
    ap.add_argument("--device", type=int, help="indice do dispositivo (veja --list)")
    ap.add_argument("--allow-cpu", action="store_true", help="permite CPU OpenCL (so para testes)")
    ap.add_argument("--wallet", type=int, help="numero da carteira/puzzle (1-160)")
    ap.add_argument("--walks", type=int, default=1 << 15, help="walks em paralelo (padrao 32768)")
    ap.add_argument("--grp-half", type=int, default=256, help="metade do grupo por rodada (padrao 256)")
    ap.add_argument("--local-size", type=int, default=64, help="work-group size (padrao 64 = 1 wavefront)")
    ap.add_argument("--target-ms", type=float, default=300.0,
                    help="duracao alvo de cada lancamento do kernel (evita o TDR do Windows)")
    ap.add_argument("--rounds", type=int, help="fixa rodadas por lancamento (desativa o ajuste automatico)")
    ap.add_argument("--random", action="store_true",
                    help="pontos iniciais aleatorios (padrao); nao pergunta nada")
    ap.add_argument("--start", type=lambda x: int(x, 16), metavar="HEX",
                    help="modo manual: chave inicial do trecho a varrer (hex)")
    ap.add_argument("--end", type=lambda x: int(x, 16), metavar="HEX",
                    help="modo manual: chave final do trecho (hex; padrao = fim da faixa do puzzle)")
    ap.add_argument("--selftest", action="store_true", help="autoteste completo e sai")
    ap.add_argument("--skip-selftest", action="store_true", help="pula o autoteste rapido do inicio")
    ap.add_argument("--bench", type=float, nargs="?", const=60.0, metavar="SEG",
                    help="mede a velocidade por SEG segundos (padrao 60) sem procurar")
    args = ap.parse_args()

    if args.list:
        for i, (p, d) in enumerate(list_devices()):
            print(f"[{i}] {d.name.strip()}  |  {p.name.strip()}  |  {cl.device_type.to_string(d.type)}  |  "
                  f"{d.max_compute_units} CUs, {d.global_mem_size // 2**20} MB")
        return

    plat, dev = pick_device(args)
    print(f"{BLUE}Usando GPU: {BOLD}{CYAN}{dev.name.strip()}{RESET}  ({plat.name.strip()})")
    ctx = cl.Context([dev])
    queue = cl.CommandQueue(ctx)

    local = args.local_size
    n_walks = max(local, (args.walks // local) * local)
    H = args.grp_half
    gtab_bytes = (H + 1) * 64
    if gtab_bytes > dev.max_constant_buffer_size:
        sys.exit(f"{RED}--grp-half {H} gera tabela de {gtab_bytes} B, maior que o limite constante "
                 f"da GPU ({dev.max_constant_buffer_size} B).{RESET}")
    while (H + 1) * 8 * n_walks * 4 > dev.max_mem_alloc_size and n_walks > local:
        n_walks = max(local, (n_walks // 2 // local) * local)
    if n_walks != max(local, (args.walks // local) * local):
        print(f"{YELLOW}Walks reduzidos para {n_walks} para caber no limite de memoria da GPU.{RESET}")

    t0 = time.time()
    print(f"{BLUE}Compilando o kernel OpenCL (a 1a vez pode levar de 30 s a alguns minutos)...{RESET}")
    prg = build_program(ctx, H)
    print(f"{GREEN}Kernel compilado em {time.time() - t0:.1f}s{RESET}")

    if args.selftest:
        print(f"{BLUE}Autoteste completo:{RESET}")
        ok = selftest(ctx, queue, prg, H, local, full=True)
        print(f"{GREEN}AUTOTESTE OK{RESET}" if ok else f"{RED}AUTOTESTE FALHOU{RESET}")
        sys.exit(0 if ok else 1)

    if not args.skip_selftest:
        print(f"{BLUE}Autoteste rapido...{RESET}")
        if not selftest(ctx, queue, prg, H, local, full=False):
            sys.exit(f"{RED}O autoteste falhou: o compilador/driver gerou um kernel incorreto. "
                     f"Nao confie nos resultados.{RESET}")
        print(f"{GREEN}Autoteste OK{RESET}")

    wallet = args.wallet
    if wallet is None:
        try:
            wallet = int(input(f"{CYAN}Digite o numero da carteira (1-160):{RESET} ").strip())
        except ValueError:
            sys.exit(f"{RED}Numero invalido.{RESET}")
    if not 1 <= wallet <= 160:
        sys.exit(f"{RED}Numero invalido: use 1-160.{RESET}")
    target, min_key, max_key = load_wallet(wallet)
    print(f"{YELLOW}Hash160 alvo: {BOLD}{target.hex()}{RESET}")
    print(f"{YELLOW}Faixa: min={BOLD}{CYAN}{min_key:#x}{RESET}{YELLOW}, max={BOLD}{CYAN}{max_key:#x}{RESET}")

    kpr = 2 * H + 1
    start_key, end_key = args.start, args.end
    if (start_key is None and end_key is None and not args.random and args.bench is None
            and sys.stdin.isatty()):
        ans = input(f"{CYAN}Sortear os pontos iniciais aleatoriamente? [S/n]:{RESET} ").strip().lower()
        if ans in ("n", "nao", "não"):
            try:
                t = input(f"{CYAN}Chave inicial em hex (Enter = {min_key:#x}):{RESET} ").strip()
                start_key = int(t, 16) if t else min_key
                t = input(f"{CYAN}Chave final em hex (Enter = {max_key:#x}):{RESET} ").strip()
                end_key = int(t, 16) if t else max_key
            except ValueError:
                sys.exit(f"{RED}Valor hexadecimal invalido.{RESET}")

    sweep_rounds = None          # None = busca aleatoria sem fim; numero = varredura finita
    if start_key is not None or end_key is not None:
        start_key = min_key if start_key is None else start_key
        end_key = max_key if end_key is None else end_key
        if not (min_key <= start_key <= end_key <= max_key):
            sys.exit(f"{RED}O trecho {start_key:#x}..{end_key:#x} precisa estar dentro da faixa do "
                     f"puzzle ({min_key:#x}..{max_key:#x}) com inicio <= fim.{RESET}")
        total_keys = end_key - start_key + 1
        # nao use mais walks do que o trecho comporta
        need = -(-total_keys // kpr)
        n_walks = min(n_walks, max(local, -(-need // local) * local))
        seg = -(-total_keys // n_walks)              # chaves por walk (teto)
        sweep_rounds = -(-seg // kpr)                # rodadas ate cobrir cada segmento
        # o 1o grupo de um walk cobre [seed-H, seed+H]: seed = inicio do segmento + H
        seeds = [start_key + i * seg + H for i in range(n_walks)]
        print(f"{BLUE}Varredura manual: {start_key:#x} .. {end_key:#x} "
              f"({total_keys} chaves em {n_walks} segmentos de {seg}; {sweep_rounds} rodadas){RESET}")
    else:
        range_len = max_key - min_key + 1
        min_seed = kpr // 2
        seeds = []
        for _ in range(n_walks):
            k = min_key + secrets.randbelow(range_len)
            seeds.append(max(k, min_seed))
        print(f"{BLUE}Iniciando busca: {n_walks} walks x {kpr} chaves/rodada{RESET}")
        print(f"{CYAN}Ponto inicial aleatorio (walk 0): {BOLD}{seeds[0]:x}{RESET}")

    s = Searcher(ctx, queue, prg, n_walks, H, local)
    s.set_target(target)
    s.seed(seeds)

    rounds = args.rounds or 1
    total = 0
    start = time.time()
    last_draw = 0.0
    bench_end = start + args.bench if args.bench else None
    samples = collections.deque([(start, 0)])      # janela de ~10 s para a taxa "agora"
    status = StatusLine()

    def draw(now):
        avg = total / max(now - start, 1e-9)
        while len(samples) > 1 and now - samples[0][0] > 10:
            samples.popleft()
        t0, k0 = samples[0]
        cur = (total - k0) / max(now - t0, 1e-9)
        samples.append((now, total))
        if sweep_rounds is not None:
            pct = 100.0 * s.round_base / sweep_rounds
            left = (sweep_rounds - s.round_base) * n_walks * kpr
            eta = left / avg if avg > 0 else float("inf")
            head = f"Rodada {fmt_int(s.round_base)}/{fmt_int(sweep_rounds)} ({pct:.6f}%)"
            tail = f" | faltam ~{fmt_eta(eta)}"
        else:
            head, tail = f"Rodada {fmt_int(s.round_base)}", ""
        status.update(f"{CYAN}{head} | {fmt_int(total)} chaves | "
                      f"{fmt_rate(cur)} Mkeys/s agora, {fmt_rate(avg)} media{tail}{RESET}")

    try:
        while True:
            run_rounds = rounds
            if sweep_rounds is not None:
                run_rounds = min(rounds, sweep_rounds - s.round_base)
            t1 = time.time()
            key = s.run(run_rounds)
            dt = time.time() - t1
            total += n_walks * run_rounds * kpr
            now = time.time()
            if key is not None:
                status.end()
                report_match(key, target)
                break
            if sweep_rounds is not None and s.round_base >= sweep_rounds:
                draw(now)
                status.end()
                print(f"{YELLOW}Trecho concluido ({fmt_int(total)} chaves verificadas): "
                      f"chave NAO encontrada.{RESET}")
                break
            if args.rounds is None and dt > 0:
                # mantem cada lancamento perto de --target-ms (cresce no maximo 2x por vez)
                rounds = int(max(1, min(rounds * 2, rounds * (args.target_ms / 1000.0) / dt)))
            if now - last_draw >= 1.0:
                last_draw = now
                draw(now)
            if bench_end and now >= bench_end:
                avg = total / (now - start)
                status.end()
                print(f"{GREEN}Benchmark: {fmt_rate(avg)} Mkeys/s em media ({fmt_int(total)} chaves){RESET}")
                break
    except KeyboardInterrupt:
        status.end()
        print(f"{YELLOW}Interrompido. Rodadas: {fmt_int(s.round_base)}, "
              f"chaves verificadas: {fmt_int(total)}{RESET}")
    finally:
        s.release()


def report_match(key, target):
    h = hash160_of_key(key)
    kh = f"{key:064x}"
    if h != target:
        print(f"{RED}A GPU reportou {kh}, mas a verificacao em CPU NAO bate com o alvo "
              f"(falso positivo?). Ignorando.{RESET}")
        return
    fn = f"found_key_{h.hex()[:8]}.txt"
    with open(fn, "w", encoding="utf-8") as f:
        f.write(f"Private Key: {kh}\nHash160: {h.hex()}\nFound at: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
    print(f"\n{BOLD}{GREEN}CHAVE ENCONTRADA!{RESET}")
    print(f"{GREEN}Private Key: {BOLD}{kh}{RESET}")
    print(f"{GREEN}Hash160:     {BOLD}{h.hex()}{RESET}")
    print(f"{GREEN}Salva em: {BOLD}{fn}{RESET}")


if __name__ == "__main__":
    main()
