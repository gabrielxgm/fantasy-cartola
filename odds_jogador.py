"""Odds de cada jogador marcar, guardadas para comparar com as previsões do modelo do Claude FC.
Por enquanto SÓ GUARDA: nada daqui entra na escalação. Só usa as odds como previsão de gol: não há nada de aposta aqui.

Fonte: the-odds-api.com (plano grátis, 500 créditos por mês; cada jogo custa 1). A chave fica em chave_odds.txt (fora do
GitHub); sem ela, o script não faz nada. Duas coletas por rodada aberta: "véspera" (o mercado fecha em até 26 h) e
"fechamento" (em até 75 min). Um pedido por vez, e para no primeiro erro ou com menos de RESERVA créditos.

Grava odds_gols.csv na pasta da liga, uma linha por jogador e casa: event_id, data, momento, baixado_em, casa, nome (como a
fonte escreve), player_id (vazio se não deu para ter certeza de quem é), odd.

  python odds_jogador.py --liga premier              # só se for hora de alguma das duas coletas
  python odds_jogador.py --liga premier --avulsa 36  # jogos que começam nas próximas 36 h, com qualquer mercado
"""
import argparse
import csv
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from difflib import SequenceMatcher

import pontuacao as P

BASE = "https://api.the-odds-api.com/v4/sports/"
ARQ_CHAVE = P.RAIZ / "chave_odds.txt"
ESPORTE = {"laliga": "soccer_spain_la_liga", "premier": "soccer_epl"}   # a Champions não tem odds de jogador
MERCADO = "player_goal_scorer_anytime"
VESPERA, FECHAMENTO = timedelta(hours=26), timedelta(minutes=75)
RESERVA = 40        # créditos que sobram sempre, para não estourar o mês
PAUSA = 1.0
COLUNAS = ["event_id", "data", "momento", "baixado_em", "casa", "nome", "player_id", "odd"]
TIMES = {"Athletic Bilbao": "Athletic Club", "Deportivo La Coruña": "Deportivo de A Coruña", "CA Osasuna": "Osasuna",
         "Real Racing Club de Santander": "Real Racing Club", "Alavés": "Deportivo Alavés",
         # Champions (odds do jogo, no odds.py)
         "Club Brugge": "Club Brugge KV", "Inter Milan": "Inter", "Lille": "LOSC Lille", "Slavia Praha": "SK Slavia Praha",
         "Napoli": "SSC Napoli", "Sporting Lisbon": "Sporting CP", "Bayern Munich": "FC Bayern München"}
# nome da fonte que não dá para achar sozinho no elenco -> nome no elencos.csv
JOGADORES = {"Juan Camilo Hernandez Suarez": "Cucho Hernández"}
TIRAR = {"de", "da", "do", "dos", "das", "del", "la", "el", "al", "di", "van", "von", "jr", "junior"}


def simples(texto):
    """Palavras sem acento, em minúsculas ('Kenneth Ødegård' -> ['kenneth', 'odegard'])."""
    t = str(texto).translate(str.maketrans({"ø": "o", "Ø": "O", "đ": "d", "Đ": "D", "ł": "l", "Ł": "L", "ı": "i", "ß": "ss", "æ": "ae", "Æ": "Ae"}))
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode().lower()
    return re.findall(r"[a-z0-9]+", t.replace("'", ""))


def achar_time(nome, times):
    """Nome do time no partidas.csv, ou None."""
    nome = TIMES.get(nome, nome)
    if nome in times:
        return nome
    limpo = lambda t: {p for p in simples(t) if p not in ("fc", "cf", "ud", "afc", "and", "club")}
    iguais = [t for t in times if limpo(t) == limpo(nome)]
    return iguais[0] if len(iguais) == 1 else None


def semelhanca(a, b):
    """Quanto dois nomes parecem a mesma pessoa (0 = não dá para dizer). Só o primeiro nome em comum não basta."""
    pa, pb = [p for p in simples(a) if p not in TIRAR], [p for p in simples(b) if p not in TIRAR]
    if not pa or not pb:
        return 0.0
    if pa == pb or "".join(pa) == "".join(pb):
        return 10.0
    nota, forte = 0.0, len(pa) == 1 or len(pb) == 1
    for i, x in enumerate(pa):
        k, melhor = max(enumerate(1.0 if x == y else SequenceMatcher(None, x, y).ratio() if min(len(x), len(y)) >= 5 else 0.0 for y in pb),
                        key=lambda v: v[1])
        if melhor >= 0.85:
            nota += melhor
            forte |= i > 0 or k > 0
    if not nota or not forte:
        return 0.0
    return nota + (0.3 if pa[0][0] == pb[0][0] else 0.0) + (0.2 if pa[-1] == pb[-1] else 0.0)


def ligar_nomes(nomes, elenco):
    """{nome da fonte: player_id}. Cada jogador fica com um nome só; empate ou dúvida fica de fora."""
    pares = {}
    for n in nomes:
        notas = sorted(((semelhanca(JOGADORES.get(n, n), j), pid) for pid, j in elenco.items()), reverse=True)
        if notas and notas[0][0] >= 1.0 and (len(notas) == 1 or notas[0][0] - notas[1][0] >= 0.15):
            pares[n] = notas[0]
    donos = defaultdict(list)
    for n, (nota, pid) in pares.items():
        donos[pid].append((nota, n))
    certo = {}
    for pid, v in donos.items():
        v.sort(reverse=True)
        if len(v) == 1 or v[0][0] - v[1][0] >= 0.15:
            certo[v[0][1]] = pid
    return certo


class Fim(Exception):
    """Erro que interrompe a coleta (nunca traz o endereço, que contém a chave)."""


def pedir(caminho, chave, **q):
    """(resposta, créditos que restam)"""
    endereco = BASE + caminho + "?" + urllib.parse.urlencode({**q, "apiKey": chave})
    try:
        with urllib.request.urlopen(endereco, timeout=40) as r:
            return json.loads(r.read(20_000_000)), float(r.headers.get("x-requests-remaining") or 0)
    except urllib.error.HTTPError as e:
        raise Fim(f"a fonte respondeu {e.code}") from None
    except Exception as e:
        raise Fim(type(e).__name__) from None


def hora_local(texto):
    return datetime.fromisoformat(texto.replace("Z", "+00:00")).astimezone().replace(tzinfo=None)


def jogos_da_vez(liga, agora, avulsa=None):
    """(momento, jogos do partidas.csv) que é hora de buscar."""
    dados = P.carregar(liga=liga, congelar=False)
    if avulsa:
        return "avulsa", [p for p in dados.partidas if p["status"] == "agendado" and p["data"]
                          and agora < P.data(p["data"]) <= agora + timedelta(hours=avulsa)]
    r = dados.rodada_aberta()
    falta = r.inicio - agora if r else None
    if not r or not timedelta(0) < falta <= VESPERA:
        return None, []
    return ("fechamento" if falta <= FECHAMENTO else "véspera"), list(r.jogos)


def coletar(liga, agora=None, avulsa=None):
    """Texto do que foi feito (None se não era hora)."""
    agora = agora or datetime.now()
    if not ARQ_CHAVE.exists():
        return None
    momento, jogos = jogos_da_vez(liga, agora, avulsa)
    pasta = P.RAIZ / P.LIGAS[liga]["dados"]
    arq = pasta / "odds_gols.csv"
    antigas = P.ler_csv(arq)
    feitos = {l["event_id"] for l in antigas if l["momento"] == momento}
    jogos = [j for j in jogos if j["event_id"] not in feitos]
    if not jogos:
        return None
    chave = ARQ_CHAVE.read_text(encoding="utf-8-sig").strip()
    nomes_times = {j[k] for j in P.ler_csv(pasta / "partidas.csv") for k in ("mandante", "visitante")}
    elencos = defaultdict(dict)
    for l in P.ler_csv(pasta / "elencos.csv"):
        if l["player_id"]:
            elencos[l["time_id"]][l["player_id"]] = l["jogador"]
    novas, avisos, com, total_nomes, ligados, restam = [], [], 0, 0, 0, None
    try:
        eventos, restam = pedir(f"{ESPORTE[liga]}/events", chave)       # a lista de jogos não gasta crédito
        por_jogo = {}
        for e in eventos:
            a, b = achar_time(e["home_team"], nomes_times), achar_time(e["away_team"], nomes_times)
            if not a or not b:
                avisos.append(f"time desconhecido: {e['home_team']} x {e['away_team']}")
                continue
            por_jogo[(a, b)] = e
        for j in sorted(jogos, key=lambda j: j["data"]):
            e = por_jogo.get((j["mandante"], j["visitante"]))
            if not e or abs(hora_local(e["commence_time"]) - P.data(j["data"])) > timedelta(days=1) or P.data(j["data"]) <= agora:
                continue
            if restam < RESERVA:
                avisos.append(f"só restam {restam:.0f} créditos no mês: parei")
                break
            time.sleep(PAUSA)
            o, restam = pedir(f"{ESPORTE[liga]}/events/{e['id']}/odds", chave, regions="us", markets=MERCADO, oddsFormat="decimal")
            precos = [(c["key"], x["description"], float(x["price"])) for c in o.get("bookmakers", []) for m in c["markets"]
                      if m["key"] == MERCADO for x in m["outcomes"]
                      if x.get("name") == "Yes" and x.get("description") and x["description"] != "No Scorer" and float(x["price"]) > 1]
            if not precos:
                continue
            nomes = {n for _, n, _ in precos}
            quem = ligar_nomes(nomes, {**elencos[j["mandante_id"]], **elencos[j["visitante_id"]]})
            com, total_nomes, ligados = com + 1, total_nomes + len(nomes), ligados + len(quem)
            hora = f"{datetime.now():%Y-%m-%d %H:%M}"
            novas += [dict(zip(COLUNAS, (j["event_id"], j["data"], momento, hora, casa, n, quem.get(n, ""), odd))) for casa, n, odd in precos]
    except Fim as e:
        avisos.append(str(e))
    if novas:
        tmp = arq.with_name(arq.name + ".tmp")
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, COLUNAS)
            w.writeheader()
            w.writerows(antigas + novas)
        for _ in range(40):                                              # o servidor pode estar lendo o arquivo
            try:
                os.replace(tmp, arq)
                break
            except PermissionError:
                time.sleep(0.25)
        else:
            avisos.append("não consegui gravar (arquivo em uso)")
    return (f"odds de gol ({momento}): {com} de {len(jogos)} jogos, {ligados} de {total_nomes} nomes ligados"
            + (f", restam {restam:.0f} créditos" if restam is not None else "") + (f" ({'; '.join(sorted(set(avisos)))[:200]})" if avisos else ""))


def main():
    for fluxo in (sys.stdout, sys.stderr):
        if hasattr(fluxo, "reconfigure"):
            fluxo.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--liga", default="laliga", choices=list(ESPORTE))
    ap.add_argument("--avulsa", type=float, metavar="HORAS", help="busca os jogos que começam nas próximas HORAS")
    args = ap.parse_args()
    feito = coletar(args.liga, avulsa=args.avulsa)
    if feito:
        print(feito)
    return 0


if __name__ == "__main__":
    sys.exit(main())
