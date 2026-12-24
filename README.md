# cacagpu-opencl
É uma versão do cacagpu do mestre caçatal do repositório: https://github.com/lmajowka/cacagpu , mas para as placas AMD. No meu caso, foi usado a placa AMD RX 580,   Está rodando 100 Mkeys/s na minha placa. Ainda coloquei a opçõa de range, caso desejar. Agradecimentos ao Claude.ai pelos ajustes finais


# cacagpu para OpenCL (AMD RX 580)

Adaptado do repositório do mestre caçatal [lmajowka/cacagpu](https://github.com/lmajowka/cacagpu) (Go + CUDA) para **OpenCL + Python**, para rodar
nativamente no Windows em GPUs AMD. Mesmo algoritmo do original: walks aleatórios, grupo de 513 chaves por rodada,
**uma** inversão em lote por rodada, simetria ±, comparação direta do hash160.
Uso restrito aos puzzles (como no projeto original).

## Instalação (Windows)

1. Driver AMD Adrenalin atualizado (ele já traz o runtime OpenCL).
2. Python 3.9+ e:
   ```
   pip install pyopencl numpy
   ```
3. Confira que a placa aparece:
   ```
   python puzzle_amd.py --list
   ```

> Não use WSL:No caso das placas de víedo AMD o WSL não expõe OpenCL de placas AMD Polaris. Rode direto no Windows (cmd/PowerShell).
> Não é preciso compilador, Go, nem CUDA.

## Uso

```

Entre na pasta cacagpu-opencl com o comando cd  cacagpu-opencl:

python puzzle_amd.py --selftest          # valida o kernel compilado na SUA GPU contra a CPU
python puzzle_amd.py --wallet 71 --bench # mede Mkeys/s por 60 s, sem procurar
python puzzle_amd.py --wallet 71         # procura (sem --wallet ele pergunta o número, como o original)
```

- A primeira execução compila o kernel (pode levar de 30 s a alguns minutos); depois fica em cache.
- A cada início roda um autoteste rápido; se o compilador/driver gerar um kernel errado, o programa **aborta**.
- Ao achar uma chave, ela é conferida em CPU e gravada em `found_key_<prefixo>.txt`.
- O progresso é uma única linha, atualizada a cada 1 s: rodada atual (e total, na varredura manual), chaves verificadas, Mkeys/s "agora" (janela de 10 s) e média, e o tempo restante estimado na varredura. Ctrl+C interrompe e mostra o resumo.
- **Pare o BitCrack antes** de rodar: os dois disputariam a mesma GPU e a medição ficaria falsa.

## Escolher onde os walks começam

Por padrão os pontos iniciais são **sorteados** (uma vez, no início). Você também pode indicar o trecho:

```
python puzzle_amd.py --wallet 71 --random                         # sorteio, sem perguntar nada
python puzzle_amd.py --wallet 71 --start 400000000000000000 --end 4000FFFFFFFFFFFFFF
python puzzle_amd.py --wallet 71 --start 5A0000000000000000       # fim = fim da faixa do puzzle
```

Sem nenhuma dessas opções, o programa pergunta "Sortear os pontos iniciais aleatoriamente? [S/n]";
respondendo **n**, ele pede a chave inicial e a final (Enter = limites do puzzle).

No modo manual o trecho `[start, end]` é dividido em partes iguais, uma por walk, e **varrido por inteiro, sem
buracos**; ao terminar, o programa avisa que o trecho acabou sem achar a chave. Ele mostra a porcentagem
concluída e pode verificar umas poucas chaves além do `--end` (nunca aquém). Os valores são em hexadecimal, com ou
sem `0x`, e precisam estar dentro da faixa do puzzle.

## Ajuste de desempenho (use `--bench 60` para comparar)

| Opção | Padrão | O que mexer |
|---|---|---|
| `--walks` | 32768 | 16384 / 32768 / 65536. Mais walks = mais memória (≈ 8 KB por walk com o padrão) |
| `--grp-half` | 256 | 128 ou 256. Menor usa menos memória; maior dilui melhor a inversão |
| `--local-size` | 64 | 64 (1 wavefront), 128 ou 256 |
| `--target-ms` | 300 | duração de cada lançamento; mantenha < ~1000 para evitar o timeout (TDR) do Windows |

Compare sempre a taxa "agora" (por intervalo), não só a média.

## O que mudou em relação ao CUDA

| CUDA original | Esta versão |
|---|---|
| Limbs de 64 bits + `__int128` | 8 limbs de 32 bits; produto 32×32→64 (a GCN não tem mul de 64 bits nativo) |
| `__constant__`, `__ldg`, `atomicCAS` | `__constant`, leituras diretas, `atomic_cmpxchg` |
| Prefixos da inversão em memória local por thread | Buffer global intercalado `[limb][walk]` (acessos coalescidos) |
| Tabela de G e seeds calculados em kernels | Tabela de G calculada no host (Python); seeds calculados na GPU |
| SHA-256/RIPEMD-160 com loops desenrolados pelo compilador | Código linear gerado com constantes literais (`tools/gen_hashes.py`) |
| Host em Go/cgo | Host em Python/pyopencl (o gargalo é o kernel, o host só dispara e lê o resultado) |

O kernel (`secp256k1.cl`) é gerado: edite `secp256k1.cl.in` e rode
`python tools/gen_hashes.py secp256k1.cl.in secp256k1.cl`.

## Validação

Validado com OpenCL na CPU (pocl) contra uma implementação de referência em Python: hash160 de chaves fixas e
aleatórias; **cobertura** (cada chave do grupo, incluindo ±`GRP_HALF`, é achada, e rodadas consecutivas se emendam
sem buracos nem sobreposição); estado persistente entre lançamentos; e a busca completa achando a chave conhecida
do puzzle #20 com os dados do repositório.A velocidade na RX 580 e a compilação pelo driver AMD precisam ser conferidas por você
(`--selftest` e `--bench`).
