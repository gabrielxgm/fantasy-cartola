"""Sobe o servidor do fantasy sozinho ao entrar no Windows (tarefa "Fantasy Champions - servidor").

Espera o Tailscale ter o IP deste PC (o servidor escuta nele), sobe `servidor.py --host IP` sem janela e,
se ele cair, sobe de novo. Se já houver um servidor respondendo na porta (ex.: aberto à mão), só fica olhando.
HTTPS: se o HTTPS estiver ligado no painel do Tailscale (DNS > HTTPS Certificates), pega o certificado do nome
deste PC com "tailscale cert" (em certificados/, fora do git), sobe o servidor com ele e tenta renovar uma vez por
dia (o Tailscale só troca quando o atual está perto de vencer); certificado novo = servidor reiniciado.
Mensagens em servidor_automatico.log (na pasta do projeto).

  pythonw servidor_automatico.py     # o que a tarefa roda
Parar: desativar a tarefa no Agendador e encerrar o "python.exe servidor.py" (ou reiniciar o PC).
"""
import os
import shutil
import socket
import json
import ssl
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

PASTA = Path(__file__).resolve().parent
PORTA = 8000
# IP deste PC no Tailscale: descoberto com "tailscale ip -4" (ou fixado na variável de ambiente FANTASY_IP)
TAILSCALE_EXE = shutil.which("tailscale") or r"C:\Program Files\Tailscale\tailscale.exe"
LOG = PASTA / "servidor_automatico.log"
LINHAS_LOG = 5000
SEM_JANELA = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CERTIFICADOS = PASTA / "certificados"
CERT, CHAVE = CERTIFICADOS / "site.crt", CERTIFICADOS / "site.key"
RENOVAR_A_CADA = 24 * 3600
_processo = None   # o servidor.py rodando agora (para reiniciar quando o certificado for renovado)


def registrar(msg):
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}  [automático] {msg}\n")


def encurtar_log():
    if LOG.exists():
        linhas = LOG.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        if len(linhas) > LINHAS_LOG:
            LOG.write_text("".join(linhas[-LINHAS_LOG:]), encoding="utf-8")


def ip_tailscale():
    """IPv4 deste PC no Tailscale, ou None se o Tailscale ainda não subiu."""
    if os.environ.get("FANTASY_IP"):
        return os.environ["FANTASY_IP"]
    try:
        saida = subprocess.run([TAILSCALE_EXE, "ip", "-4"], capture_output=True, text=True, timeout=15,
                               creationflags=SEM_JANELA).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return None
    return saida[0] if saida else None


def ip_disponivel(ip):
    """O IP já existe neste PC? (dá para abrir um socket nele)"""
    try:
        with socket.socket() as s:
            s.bind((ip, 0))
        return True
    except OSError:
        return False


def esperar_ip():
    while True:
        ip = ip_tailscale()
        if ip and ip_disponivel(ip):
            return ip
        time.sleep(10)


def ja_tem_servidor(ip):
    # pelo IP o certificado não confere (ele é do nome do PC): aqui só interessa se alguém responde na porta
    sem_conferir = ssl.create_default_context()
    sem_conferir.check_hostname = False
    sem_conferir.verify_mode = ssl.CERT_NONE
    for url in (f"https://{ip}:{PORTA}/api/estado", f"http://{ip}:{PORTA}/api/estado"):
        try:
            if urllib.request.urlopen(url, timeout=5, context=sem_conferir).status == 200:
                return True
        except Exception:
            pass
    return False


def dominio_https():
    """Nome deste PC com certificado liberado no Tailscale (HTTPS ligado no painel), ou None."""
    try:
        r = subprocess.run([TAILSCALE_EXE, "status", "--json"], capture_output=True, text=True, timeout=15,
                           creationflags=SEM_JANELA)
        dominios = json.loads(r.stdout).get("CertDomains") or []
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return dominios[0] if dominios else None


def renovar_certificado(dominio):
    """Pede o certificado ao Tailscale. Devolve True se os arquivos mudaram (certificado novo)."""
    antes = CERT.read_bytes() if CERT.exists() else b""
    CERTIFICADOS.mkdir(exist_ok=True)
    try:
        r = subprocess.run([TAILSCALE_EXE, "cert", "--cert-file", str(CERT), "--key-file", str(CHAVE), dominio],
                           capture_output=True, text=True, timeout=180, creationflags=SEM_JANELA)
    except (OSError, subprocess.SubprocessError) as e:
        registrar(f"certificado: falhou ({e})")
        return False
    if r.returncode != 0:
        registrar(f"certificado: falhou ({(r.stderr or r.stdout).strip()[:200]})")
        return False
    novo = CERT.read_bytes() != antes
    if novo:
        registrar(f"certificado HTTPS {'renovado' if antes else 'obtido'} para {dominio}")
    return novo


def vigiar_certificado(dominio):
    """Uma vez por dia tenta renovar; se veio certificado novo, derruba o servidor (o laço o sobe de novo)."""
    while True:
        time.sleep(RENOVAR_A_CADA)
        if renovar_certificado(dominio) and _processo and _processo.poll() is None:
            registrar("reiniciando o servidor com o certificado novo")
            _processo.terminate()


def main():
    encurtar_log()
    registrar("iniciado; esperando o Tailscale")
    global _processo
    ip = esperar_ip()
    registrar(f"Tailscale pronto ({ip})")
    dominio = None
    falhas_seguidas = 0
    while True:
        if ja_tem_servidor(ip):             # outro servidor já está no ar (aberto à mão): não briga pela porta
            time.sleep(60)
            continue
        inicio = time.time()
        if not dominio:                     # HTTPS ligado depois (ou Tailscale ainda subindo): confere a cada subida
            dominio = dominio_https()
            if dominio:
                renovar_certificado(dominio)
                threading.Thread(target=vigiar_certificado, args=(dominio,), daemon=True).start()
        https = bool(dominio) and CERT.exists() and CHAVE.exists()
        extra = ["--cert", str(CERT), "--chave", str(CHAVE), "--nome", dominio] if https else []
        registrar(f"subindo o servidor ({f'https://{dominio}:{PORTA}' if https else f'http://{ip}:{PORTA}'})")
        with LOG.open("a", encoding="utf-8") as saida:
            _processo = subprocess.Popen([str(Path(sys.executable).with_name("python.exe")), "-u", "servidor.py",
                                          "--host", ip, "--porta", str(PORTA), *extra],
                                         cwd=PASTA, stdout=saida, stderr=subprocess.STDOUT,
                                         env={**os.environ, "PYTHONIOENCODING": "utf-8"}, creationflags=SEM_JANELA)
            _processo.wait()
        r = _processo
        durou = time.time() - inicio
        falhas_seguidas = falhas_seguidas + 1 if durou < 60 else 0
        espera = min(300, 10 * 2 ** min(falhas_seguidas, 5))     # caiu logo de cara várias vezes: espera mais
        registrar(f"o servidor parou (código {r.returncode}, ficou {durou / 60:.1f} min no ar); subindo de novo em {espera} s")
        time.sleep(espera)
        ip = esperar_ip()                   # Tailscale caiu (ex.: PC acordando): espera voltar


if __name__ == "__main__":
    try:
        main()
    except Exception as e:                  # sem janela: o log é o único lugar onde alguém vê o erro
        registrar(f"ERRO: {type(e).__name__}: {e}")
        raise
