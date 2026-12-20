"""Odds das casas de apostas viram gols esperados de cada jogo, para o modelo do Claude FC (claude_fc.py).

Fonte: football-data.co.uk (CSVs gratuitos, 2 pedidos por vez): o arquivo da temporada (jogos já disputados) e o dos
próximos jogos, que sai na véspera (sexta para o fim de semana, terça para o meio da semana). Vale a média das casas
ANTES do jogo (colunas Avg...), nunca a de fechamento (AvgC...), que sairia depois do fechamento do mercado.
Só usa as odds para estimar os gols: não há nada de aposta aqui.

Grava odds.csv na pasta da liga: event_id, data, mandante, visitante, gols_mandante_esp, gols_visitante_esp, origem,
atualizado_em. Jogo sem odds fica de fora do arquivo, e o modelo usa só os números dele mesmo.

  python odds.py --liga laliga
"""
import argparse
import csv
import io
import math
import os
import sys
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

import pontuacao as P

BASE = "https://www.football-data.co.uk/"
DIVISAO = {"laliga": "SP1", "premier": "E0"}   # código da liga no football-data (a Champions não tem)
# nomes do football-data que não dá para achar sozinho no partidas.csv
NOMES = {"Alaves": "Deportivo Alavés", "Ath Bilbao": "Athletic Club", "Ath Madrid": "Atlético Madrid", "Barcelona": "FC Barcelona",
         "Betis": "Real Betis", "Celta": "Celta Vigo", "Espanol": "Espanyol", "Girona": "Girona FC",
         "La Coruna": "Deportivo de A Coruña", "Levante": "Levante UD", "Malaga": "Málaga CF", "Oviedo": "Real Oviedo",
         "Santander": "Real Racing Club", "Sociedad": "Real Sociedad", "Vallecano": "Rayo Vallecano",
         "Brighton": "Brighton & Hove Albion", "Coventry": "Coventry City", "Hull": "Hull City", "Ipswich": "Ipswich Town",
         "Leeds": "Leeds United", "Liverpool": "Liverpool FC", "Man City": "Manchester City", "Man United": "Manchester United",
         "Newcastle": "Newcastle United", "Nott'm Forest": "Nottingham Forest", "Tottenham": "Tottenham Hotspur",
         "West Ham": "West Ham United", "Wolves": "Wolverhampton"}
DIAS_DE_FOLGA = 3                    # o próximo jogo só vale se a data bater com a do partidas.csv (até 3 dias)
COLUNAS = ["event_id", "data", "mandante", "visitante", "gols_mandante_esp", "gols_visitante_esp", "origem", "atualizado_em"]


def baixar(caminho):
    """Linhas do CSV do site. Uma tentativa só: sem odds, o modelo segue sem elas."""
    pedido = urllib.request.Request(BASE + caminho, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(pedido, timeout=45) as r:
        texto = r.read(20_000_000).decode("utf-8-sig", errors="replace")
    linhas = list(csv.DictReader(io.StringIO(texto)))
    if not linhas or "HomeTeam" not in linhas[0]:
        raise ValueError(f"{caminho}: formato inesperado")
    return linhas


def gols_esperados(linha):
    """(gols do mandante, gols do visitante) que melhor explicam as odds: dois Poisson independentes ajustados às
    chances de vitória, empate, derrota e mais de 2,5 gols, já sem a margem das casas. None se faltar alguma odd."""
    from scipy.optimize import minimize
    try:
        h, d, a, o, u = (1 / float(linha[c]) for c in ("AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5"))
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    h, d, a, o = h / (h + d + a), d / (h + d + a), a / (h + d + a), o / (o + u)
    k = np.arange(11)
    fat = np.array([math.factorial(i) for i in k])

    def perda(v):
        x, y = np.exp(v)
        m = np.outer(np.exp(-x) * x ** k / fat, np.exp(-y) * y ** k / fat)
        mais = 1 - sum(m[i, j] for i in range(3) for j in range(3 - i))
        return ((np.tril(m, -1).sum() - h) ** 2 + (np.trace(m) - d) ** 2 + (np.triu(m, 1).sum() - a) ** 2 + (mais - o) ** 2)

    x, y = np.exp(minimize(perda, [.3, .1], method="Nelder-Mead").x)
    return (float(x), float(y)) if 0.05 < x < 8 and 0.05 < y < 8 else None


def atualizar(liga, agora=None):
    """Baixa, converte e grava o odds.csv da liga. Devolve (próximos jogos com odds, próximos jogos no arquivo do site)."""
    agora = agora or datetime.now()
    pasta = P.RAIZ / P.LIGAS[liga]["dados"]
    partidas = [p for p in P.ler_csv(pasta / "partidas.csv") if p["data"]]
    jogos = {(p["mandante"], p["visitante"]): p for p in partidas}      # cada confronto só acontece uma vez por temporada
    ano = int(min(p["data"] for p in partidas)[:4]) % 100
    antigas = {l["event_id"]: l for l in P.ler_csv(pasta / "odds.csv")}
    novas, erros, proximos = dict(antigas), [], [0, 0]
    for origem, caminho in (("temporada", f"mmz4281/{ano:02d}{ano + 1:02d}/{DIVISAO[liga]}.csv"), ("próximos", "fixtures.csv")):
        try:
            linhas = baixar(caminho)
        except Exception as e:
            erros.append(f"{caminho}: {type(e).__name__}: {e}")
            continue
        finally:
            time.sleep(1)
        for l in linhas:
            if l.get("Div") != DIVISAO[liga]:
                continue
            proximos[1] += origem == "próximos"
            p = jogos.get((NOMES.get(l["HomeTeam"], l["HomeTeam"]), NOMES.get(l["AwayTeam"], l["AwayTeam"])))
            if not p:
                erros.append(f"não achei {l['HomeTeam']} x {l['AwayTeam']} no partidas.csv")
                continue
            if origem == "temporada" and antigas.get(p["event_id"], {}).get("origem") == "temporada":
                continue                                                 # já convertido, não muda mais
            if origem == "próximos":
                if p["status"] == "encerrado":
                    continue
                if abs(datetime.strptime(l["Date"], "%d/%m/%Y") - P.data(p["data"])) > timedelta(days=DIAS_DE_FOLGA):
                    continue
            g = gols_esperados(l)
            if not g:
                continue
            proximos[0] += origem == "próximos"
            novas[p["event_id"]] = {"event_id": p["event_id"], "data": p["data"], "mandante": p["mandante"], "visitante": p["visitante"],
                                    "gols_mandante_esp": round(g[0], 4), "gols_visitante_esp": round(g[1], 4),
                                    "origem": origem, "atualizado_em": f"{agora:%Y-%m-%d %H:%M}"}
    if novas != antigas:
        arq = pasta / "odds.csv"
        tmp = arq.with_name("odds.csv.tmp")
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, COLUNAS)
            w.writeheader()
            w.writerows(sorted(novas.values(), key=lambda l: (l["data"], l["event_id"])))
        for tentativa in range(40):                                      # o servidor pode estar lendo o arquivo
            try:
                os.replace(tmp, arq)
                break
            except PermissionError:
                time.sleep(0.25)
        else:
            raise PermissionError("não consegui substituir o odds.csv (arquivo em uso)")
    for e in erros:
        print(f"  {e}", file=sys.stderr)
    return proximos, len(novas), erros


def main():
    for fluxo in (sys.stdout, sys.stderr):
        if hasattr(fluxo, "reconfigure"):
            fluxo.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--liga", default="laliga", choices=list(DIVISAO))
    args = ap.parse_args()
    (com, total), todas, erros = atualizar(args.liga)
    print(f"odds: {com} de {total} próximos jogos, {todas} jogos no arquivo" + (f"; {len(erros)} aviso(s)" if erros else ""))
    return 1 if erros and not com else 0


if __name__ == "__main__":
    sys.exit(main())
