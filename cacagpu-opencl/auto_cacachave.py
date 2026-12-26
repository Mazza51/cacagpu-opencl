# Programa que gera ALEATÓRIOS com busca alta e baixa para carteira 71
#  ou outra carteira puzzle muda o 71 no comando na linha 30
# By  MAzza51- 26/12/26
# Para executar: python3 auto_cacachave.py
# A chance de uma busca completa é de aproximadamente de um bilhete da mega-sena
# Na Rx580 2 dias. Se usar outra placa mais moderna, mais rápido será

import random
import subprocess
import time

def generate_cacachave_command():
    """Gera um comando cacachave BSGS para carteira 71"""
    
    # Prefixo aleatório de 18 caracteres hexadecimais, começando com '7aa'

    prefix = '7' + 'a' + 'a' + ''.join(random.choices('0123456789abcdef', k=4))
    
    # Sufixo inicial: zeros
    suffix_start = '0' * 11 # mudei de 28 para 11 pois a chave do puzzle 71 só tem 18 digitos
    
    # Sufixo final: f's
    suffix_end = 'f' * 11 # mudei de 28 para 11 pois a chave do puzzle 71 só tem 18 digitos
    
    # Monta os valores do range
    start_value = f"{prefix}{suffix_start}" # tireio 0x do start_value = f"0x{prefix}{suffix_start}"
    end_value = f"{prefix}{suffix_end}"
    
    # Comando\ completo
    command = f"python puzzle_amd.py --wallet 71 --start {start_value} --end {end_value}"
    
    return command

def run_command(command):
    """Executa o comando no terminal"""
    print(f"\n{'='*80}")
    print(f"Executando comando...")
    print(f"Comando: {command}")
    print(f"{'='*80}\n")
    
    try:
        # Executa o comando no shell (WSL)
        result = subprocess.run(
            command,
            shell=True,
            capture_output=False,
            text=True
        )
        
        if result.returncode == 0:
            print("\n✅ Comando executado com sucesso!")
        else:
            print(f"\n❌ Erro ao executar o comando (código: {result.returncode})")
            
    except Exception as e:
        print(f"\n❌ Erro ao executar: {str(e)}")

if __name__ == "__main__":
    print("🚀 Iniciando execução automática de comandos cacachave BSGS")
    print("Pressione Ctrl+C para parar\n")
    
    contador = 0
    try:
        while True:
            contador += 1
            cmd = generate_cacachave_command()
            run_command(cmd)
            
            # Aguarda 90 segundos antes da próxima execução
            print(f"\n⏳ Aguardando 90 segundos antes da próxima execução e esfriar a CPU...")
            time.sleep(90)
            
    except KeyboardInterrupt:
        print(f"\n\n🛑 Parado pelo usuário!")
        print(f"Total de execuções: {contador}")