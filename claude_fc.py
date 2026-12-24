"""Escala o time "Claude FC" sozinho, na rodada aberta da liga (La Liga, Premier League ou Champions; padrão: La Liga).

Chamado pela tarefa de escalações (coleta_automatica.py), logo depois de cada busca das escalações prováveis
antes do fechamento do mercado: a última busca (55 min antes) deixa a escalação com a informação mais recente.

Modelo (só informação de antes da rodada):
  - estimativa base: ritmo do jogador em cada scout (metade temporada, metade últimos 5 jogos; cada jogo passado
    corrigido em parte pela força do adversário dele, PESO_ADV_PASSADO) x o quanto o
    adversário cede daquele scout à função dele (goleiro, zagueiro, lateral ofensivo/defensivo, volante, meia
    central, meia atacante, ponta, centroavante; a função sai do mapa de calor da temporada, mapas_calor.json,
    ou da posição se não houver) x rendimento do jogador em casa/fora (encolhido para o da liga);
  - goleiro, lateral e zagueiro: + 5 x chance de SG (Poisson com gols e xG meio a meio);
  - odds das casas (odds.csv, do odds.py; PESO_ODDS): entram com peso maior que o do modelo nos gols que o time deve sofrer (SG e técnico)
    e deve fazer (gols e assistências); jogo sem odds usa só os números do modelo;
  - técnico: forma x força do jogo (gols esperados a favor e contra, contra a média do time);
  - só quem está como titular na escalação provável/confirmada (sem escalação publicada do jogo: quem foi
    titular em 3 dos últimos 5 jogos); lesionado fica fora (o do elenco só sem escalação publicada), e suspenso pelos cartões também (vermelho no último jogo
    do time, ou o amarelo que suspende em cada liga, ver suspende_amarelo; sem contar os de jogo com expulsão);
  - em cima disso, uma regressão por grupo de posição (G, L+Z, M, A, T) com a estimativa base, xG e xA esperados,
    preço e chance de SG, treinada nas rodadas já encerradas (titulares); com menos de MIN_TREINO linhas no grupo,
    fica a estimativa base. A Champions tem poucas rodadas: treina também com as outras ligas (TREINO_EXTRA);
  - escolha por pontos esperados + PESO_VALORIZACAO x a valorização esperada (conta do MPV com os pontos esperados; 0 na última rodada);
  - melhor time dentro do patrimônio do Claude FC (programação inteira, scipy; sem scipy, busca por trocas), em todas
    as formações, com no máximo MAX_DEFENSORES_POR_TIME defensores do mesmo clube (sem limite na semifinal e na final
    da Champions, com 4 clubes ou menos); capitão = maior esperado;
    reservas = melhor de cada posição até o preço do titular mais barato dela; luxo = o reserva de maior esperado.

Testado rodada a rodada (cada uma prevista só com as anteriores), nas rodadas 8 a 15 da La Liga 26/27 e 8 a 38 da
25/26, 8 a 15 e 8 a 38 da Premier, e 5 a 17 da Champions 25/26. Ficaram de fora porque não ganharam: treinar com a temporada anterior, ritmos de scouts como variáveis,
mais peso na forma recente, limite de 3 jogadores por clube, capitão pelo "teto" e cercar o ataque de um time.

A escalação é segredo do Claude FC: o script não mostra nem registra os jogadores (só que salvou e o custo).

  python claude_fc.py                         # escala a rodada aberta da La Liga, se houver
  python claude_fc.py --liga champions
  python claude_fc.py --agora "2026-12-12 13:00" --times copia.json   # teste, sem tocar no arquivo de verdade
"""
import argparse
import csv
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np

import cartola as C
import pontuacao as P

NOME_TIME = "Claude FC"


GRUPO = {"G": "G", "L": "D", "Z": "D", "M": "M", "A": "A", "T": "T"}   # uma regressão por grupo
VARIAVEIS = ("m0", "xg", "xa", "preco", "sg")
RIDGE = 0.01        # regularização (com as variáveis padronizadas)
PESO_VALORIZACAO = 1.0   # escolhe por pontos esperados + este peso x valorização esperada (C$). Na temporada
                         # simulada (rodadas 8 a 15): mesmos pontos que só por pontos e ~C$ 26 a mais de patrimônio.
                         # 24/12/2026, 79 rodadas com patrimônio: peso 0 −1,1 ± 1,6 ponto por rodada, 0,5 +0,2 ± 1,1 (ficou 1).
                         # Na última rodada da temporada vale 0 (ultima_rodada; pedido do usuário, 24/12/2026).
# Hack do goleiro (pedido do usuário, 21/12/2026): titular = goleiro que com certeza não joga (suspenso, fora na escalação
# publicada, lesionado sem escalação publicada ou clube sem jogo) e o goleiro de verdade no banco, custando no máximo o
# titular: ele entra se fizer mais de 0 (o negativo vira 0) e, pela regra de 20/12/2026, valoriza ao entrar. Teste em 77
# rodadas (La Liga e Premier, 25/26 e 26/27; "lesionado" aproximado por fora dos 2 últimos jogos): 0,00 ± 0,20 ponto
# por rodada. Não ganha nem perde; o otimizador usa quando o ganho esperado paga o dinheiro parado no titular.
HACK_GOLEIRO = True
MAX_DEFENSORES_POR_TIME = 2   # goleiro + laterais + zagueiros do mesmo clube (o SG é um evento só: não empilhar).
                              # Testado: mesmos pontos (+1,1 em 26/27, -0,1 em 31 rodadas de 25/26), menos variação
PESO_ADV_PASSADO = 0.5   # quanto descontar do adversário de cada jogo passado (0 = nada, 1 = tudo). Testado contra 0:
                         # +1,4 pt/rodada em 9 rodadas de 26/27 e +1,3 em 31 de 25/26 (dentro da margem de erro)
PESO_ODDS = 0.75    # peso das odds contra o do modelo nos gols esperados (média geométrica). Testado contra 0: errou menos os
                    # pontos dos jogadores em 29 de 40 rodadas (6/9 de 26/27, 23/31 de 25/26); pontos do time, dentro da
                    # margem de erro (-0,5 em 26/27, +2,3 em 25/26). De 0,5 para 0,75: errou menos os pontos dos jogadores em
                    # 52 de 79 rodadas (La Liga e Premier, 25/26 e 26/27); pontos do time -0,8 +- 0,8, dentro da margem
PESO_XG = 0.5       # quanto do ritmo de gols e assistências vem do xG e do xA dos jogos passados (um gol de sorte em poucos jogos
                    # pesava demais). Testado contra 0: errou menos os pontos dos jogadores em 50 de 79 rodadas (-0,066 +- 0,017
                    # de erro², melhor nas 4 temporadas); pontos do time -0,2 +- 1,0, dentro da margem de erro
MEDIA_MINIMA = 1.0  # média de pontos a partir da qual o rendimento em casa/fora do próprio jogador conta: com média perto
                    # de zero, a divisão explodia (aconteceu 4 vezes em 26/27, na Premier e na Champions)
TREINO_EXTRA = {"champions": ("laliga", "premier")}   # ligas que entram também no treino da regressão. Na Champions 25/26
                    # (rodadas 5 a 17) errou menos que treinar só com ela em 13 de 13 rodadas; nas outras duas, sem ganho
CLUBES_SEM_LIMITE = 4   # com tão poucos clubes na rodada, o limite de defensores por clube não vale
MIN_TREINO = 150    # linhas de treino por grupo para usar a regressão; com menos, fica a estimativa base (m0)


# função de cada jogador pelo mapa de calor da temporada (mapas_calor.json do coletor): profundidade média x
# (ataque = 100) e abertura média |y - 50|. Limites = tercis das posições na La Liga 26/27 (dez/2026).
LIMITES_FUNCAO = {"lat_x": 47, "vol_x": 48.6, "mei_x": 56, "aberto": 28}
FUNCAO_PADRAO = {"G": "GOL", "Z": "ZAG", "L": "LAT", "M": "MC", "A": "CA", "T": "T"}


def funcoes(dados, pasta):
    """{player_id: função}: GOL, ZAG, LAT_OF/LAT_DEF, VOL/MC/MEI, PON, CA ou T (sem mapa: pela posição)."""
    try:
        mapas = json.loads((pasta / "mapas_calor.json").read_text(encoding="utf-8")).get("jogadores", {})
    except (OSError, ValueError):
        mapas = {}
    L = LIMITES_FUNCAO
    res = {}
    for pid, j in dados.jogadores.items():
        p, m = j.posicao, mapas.get(str(pid)) or {}
        if p in ("G", "T") or m.get("sem") or not m.get("pontos"):
            res[pid] = FUNCAO_PADRAO[p]
            continue
        n = sum(c for _, _, c in m["pontos"]) or 1
        x = sum(px * c for px, _, c in m["pontos"]) / n
        lado = sum(abs(py - 50) * c for _, py, c in m["pontos"]) / n
        if p == "Z":
            res[pid] = "ZAG"
        elif p == "L":
            res[pid] = "LAT_OF" if x >= L["lat_x"] else "LAT_DEF"
        elif p == "M":
            res[pid] = "PON" if lado >= L["aberto"] else "VOL" if x < L["vol_x"] else "MEI" if x >= L["mei_x"] else "MC"
        else:
            res[pid] = "PON" if lado >= L["aberto"] else "CA"
    return res


def ler_odds(dados, pasta):
    """{(rodada, time_id): (gols que o time deve fazer, gols que deve sofrer)} pelo odds.csv ({} se não houver)."""
    linhas = {l["event_id"]: l for l in P.ler_csv(Path(pasta) / "odds.csv")}
    odds = {}
    for r in dados.rodadas:
        for j in r.jogos:
            l = linhas.get(j["event_id"])
            if l:
                a, b = P.num(l, "gols_mandante_esp"), P.num(l, "gols_visitante_esp")
                if a > 0 and b > 0:
                    odds[(r.numero, int(j["mandante_id"]))], odds[(r.numero, int(j["visitante_id"]))] = (a, b), (b, a)
    return odds


def preparar(dados, R, est, rod_ev, funcao=None, odds=None):
    """Tudo o que se sabia antes da rodada R. Devolve feat(pid, tid, adv, mando) -> variáveis do jogador
    (ou None, sem histórico suficiente), ou None se ainda não há jogos encerrados."""
    pos = {pid: j.posicao for pid, j in dados.jogadores.items()}
    nome_time = {int(p["mandante_id"]): p["mandante"] for p in dados.partidas}
    nome_time.update({int(p["visitante_id"]): p["visitante"] for p in dados.partidas})
    id_time = {v: k for k, v in nome_time.items()}
    antes = lambda ev: rod_ev.get(ev, 10 ** 6) < R
    atuacoes = [a for a in dados.atuacoes if a.rodada < R]
    enc = [p for p in dados.partidas if p["status"] == "encerrado" and antes(p["event_id"])]
    if not atuacoes or not enc:
        return None

    # adversário: pontos (sem o SG) que cada time cede a cada posição, encolhido para a média
    semsg = lambda a: a.pontos - (P.SCOUTS["SG"][1] if a.scouts.get("SG") else 0)
    cedido, por_pos = defaultdict(list), defaultdict(list)
    for a in atuacoes:
        if a.player_id < 0 or a.minutos < 60:
            continue
        p = pos.get(a.player_id)
        cedido[(id_time.get(a.adversario), p)].append(semsg(a))
        por_pos[p].append(semsg(a))
    media_pos = {p: mean(v) for p, v in por_pos.items()}

    def fator_adv(adv, p, k=25):
        v = cedido.get((adv, p), [])
        return (sum(v) + k * media_pos[p]) / (len(v) + k) / media_pos[p] if media_pos.get(p, 0) > 0 else 1.0

    # por função e scout: quanto cada time cede de cada scout a cada função (só quem jogou 60+ min), encolhido
    funcao = funcao or {pid: FUNCAO_PADRAO[p] for pid, p in pos.items()}
    scouts_sem_sg = [k for k in P.SCOUTS if k != "SG"]
    ced_s, tot_s = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for a in atuacoes:
        if a.player_id < 0 or a.minutos < 60:
            continue
        fu, adv = funcao.get(a.player_id), id_time.get(a.adversario)
        for k in scouts_sem_sg:
            ced_s[(adv, fu)][k].append(a.scouts.get(k, 0))
            tot_s[fu][k].append(a.scouts.get(k, 0))
    med_s = {fu: {k: mean(v) for k, v in d_.items()} for fu, d_ in tot_s.items()}

    def fator_scout(adv, fu, k, kk=25):
        v, m = ced_s.get((adv, fu), {}).get(k, []), med_s.get(fu, {}).get(k, 0)
        return (sum(v) + kk * m) / (len(v) + kk) / m if m > 0 else 1.0

    # gols esperados: ataque e defesa de cada time, metade gols e metade xG
    est_antes = [l for l in est if antes(l["event_id"])]
    xg = Counter()
    for l in est_antes:
        xg[(l["event_id"], int(l["time_id"]))] += P.num(l, "expectedGoals")
    marc, sofr = defaultdict(list), defaultdict(list)
    for p in enc:
        a, b, ev = int(p["mandante_id"]), int(p["visitante_id"]), p["event_id"]
        pa = .5 * int(P.num(p, "gols_mandante")) + .5 * xg[(ev, a)]
        pb = .5 * int(P.num(p, "gols_visitante")) + .5 * xg[(ev, b)]
        marc[a].append(pa); sofr[a].append(pb); marc[b].append(pb); sofr[b].append(pa)
    gm = mean(int(P.num(p, "gols_mandante")) for p in enc)
    gv = mean(int(P.num(p, "gols_visitante")) for p in enc)
    mg = (gm + gv) / 2 or 1
    forca = lambda v, k=6: (sum(v) + k * mg) / (len(v) + k) / mg
    odds = odds or {}

    def gols_contra(t, adv, mando):
        g = (gv if mando == "casa" else gm) * forca(marc[adv]) * forca(sofr[t])
        return g ** (1 - PESO_ODDS) * odds[(R, t)][1] ** PESO_ODDS if (R, t) in odds else g

    hist = defaultdict(list)
    for a in sorted(atuacoes, key=lambda a: a.rodada):
        hist[a.player_id].append(a)
    xg_jogo = {(int(l["event_id"]), int(l["player_id"])): {"G": P.num(l, "expectedGoals"), "A": P.num(l, "expectedAssists")}
               for l in est_antes}
    xh = defaultdict(list)    # (minutos, xG, xA) por jogo, em ordem
    for l in sorted(est_antes, key=lambda l: l["data"]):
        xh[int(l["player_id"])].append((P.num(l, "minutesPlayed"), P.num(l, "expectedGoals"), P.num(l, "expectedAssists")))
    liga_mando = {}
    for p in "GLZMAT":
        v = [a for a in atuacoes if pos.get(a.player_id) == p]
        mp = mean(a.pontos for a in v) if v else 0
        for mm in ("casa", "fora"):
            lado = [a.pontos for a in v if a.mando == mm]
            liga_mando[(p, mm)] = mean(lado) / mp if lado and mp > 0 else 1.0

    def feat(pid, tid, adv, mando):
        p, h = pos.get(pid), hist.get(pid, [])
        preco = dados.precos.get(R, {}).get(pid)
        if p is None or preco is None or len(h) < (3 if p == "T" else 4):
            return None
        defesa = p in "GLZ"
        pts = [semsg(a) if defesa else a.pontos for a in h]
        forma = .5 * mean(pts) + .5 * mean(pts[-5:])
        base = mean(pts)
        lado = [x for x, a in zip(pts, h) if a.mando == mando]
        fm = (sum(lado) / base + 6 * liga_mando[(p, mando)]) / (len(lado) + 6) if base > MEDIA_MINIMA \
            else liga_mando[(p, mando)]
        sg = math.exp(-gols_contra(tid, adv, mando)) if defesa else 0.0
        if p == "T":
            pro = gols_contra(adv, tid, "fora" if mando == "casa" else "casa")
            contra = gols_contra(tid, adv, mando)
            m0 = forma * fm * math.sqrt((pro / (mean(marc[tid]) if marc[tid] else 1) or 1)
                                        * ((mean(sofr[tid]) if sofr[tid] else 1) / (contra or 1)))
        else:
            # ritmo do próprio jogador em cada scout (metade temporada, metade últimos 5) x o que o adversário cede
            # daquele scout à função dele. Testado: +1 pt/rodada na média de 27 limites (26/27) e +2,2 em 31 rodadas
            # da 25/26, contra o fator único por posição (fator_adv, que fica só como referência)
            sc = 0.0
            for k in scouts_sem_sg:
                # cada jogo passado conta mais contra quem cede pouco daquele scout e menos contra quem cede muito
                # gol e assistência entram misturados com o xG e o xA do jogo (PESO_XG)
                feito = [a.scouts.get(k, 0) for a in h]
                if k in ("G", "A"):
                    feito = [(1 - PESO_XG) * v + PESO_XG * xg_jogo[(a.event_id, pid)][k] for v, a in zip(feito, h)]
                cont = [v / fator_scout(id_time.get(a.adversario), funcao.get(pid), k) ** PESO_ADV_PASSADO
                        for v, a in zip(feito, h)]
                ritmo = .5 * mean(cont) + .5 * mean(cont[-5:])
                if ritmo:
                    fs = fator_scout(adv, funcao.get(pid), k)
                    if k in ("G", "A") and (R, tid) in odds:
                        # gols que as odds dão ao time contra a média dele (já com o mando, por isso sem o fm)
                        fo = odds[(R, tid)][0] / (mg * forca(marc[tid])) / fm if fm > 0 else fs
                        fs = fs ** (1 - PESO_ODDS) * fo ** PESO_ODDS
                    sc += P.SCOUTS[k][1] * ritmo * fs
            m0 = sc * fm + P.SCOUTS["SG"][1] * sg
        # xG e xA por 90 (os jogos recentes pesam mais: meia-vida de 5 jogos) x minutos esperados
        xs = xh.get(pid, [])
        n = len(xs)
        w = [0.5 ** ((n - 1 - i) / 5) for i in range(n)]
        den = sum(wi * m / 90 for wi, (m, _, _) in zip(w, xs)) or 1
        minutos = mean(a.minutos for a in h[-5:]) / 90
        return {"m0": m0, "sg": sg, "preco": preco,
                "xg": sum(wi * x for wi, (_, x, _) in zip(w, xs)) / den * minutos,
                "xa": sum(wi * x for wi, (_, _, x) in zip(w, xs)) / den * minutos}
    return feat


def mapa_jogos(r):
    jogos = {}
    for j in r.jogos:
        jogos[int(j["mandante_id"])] = (int(j["visitante_id"]), "casa", j["event_id"])
        jogos[int(j["visitante_id"])] = (int(j["mandante_id"]), "fora", j["event_id"])
    return jogos


def juntar_linhas(linhas, dados, vale, est, rod_ev, funcao=None, odds=None):
    """Acrescenta em linhas {grupo: (X, y)} os titulares (e técnicos) das rodadas encerradas em que vale(rodada)."""
    titular = {(l["event_id"], int(l["player_id"])): l.get("titular") == "True" for l in est}
    for r in dados.rodadas:
        if r.status != "encerrada" or not vale(r):
            continue
        feat = preparar(dados, r.numero, est, rod_ev, funcao, odds)
        if not feat:
            continue
        jogos = mapa_jogos(r)
        for a in dados.atuacoes:
            if a.rodada != r.numero or a.time_id not in jogos:
                continue
            adv, mando, ev = jogos[a.time_id]
            p = dados.jogadores[a.player_id].posicao
            if p != "T" and not titular.get((ev, a.player_id)):
                continue
            f = feat(a.player_id, a.time_id, adv, mando)
            if f:
                X, y = linhas[GRUPO[p]]
                X.append([1.0] + [f[v] for v in VARIAVEIS])
                y.append(a.pontos)


def treinar(dados, r_alvo, est, rod_ev, funcao=None, odds=None, liga=None, agora=None):
    """Regressão (ridge, por grupo de posição) dos pontos reais nas variáveis de antes de cada rodada
    encerrada: só titulares (e técnicos). Devolve {grupo: (coeficientes, médias, desvios)}."""
    linhas = defaultdict(lambda: ([], []))
    juntar_linhas(linhas, dados, lambda r: r.numero < r_alvo.numero, est, rod_ev, funcao, odds)
    for outra in TREINO_EXTRA.get(liga, ()):       # só as rodadas que acabaram antes de esta começar, sem odds (a Champions quase não tem no treino)
        pasta = P.RAIZ / P.LIGAS[outra]["dados"]
        if not (pasta / "partidas.csv").exists():
            continue
        d = P.carregar(pasta, agora, liga=outra, congelar=False)
        juntar_linhas(linhas, d, lambda r: r.fim < r_alvo.inicio, P.ler_csv(pasta / "estatisticas_jogadores.csv"),
                      {j["event_id"]: r.numero for r in d.rodadas for j in [*r.jogos, *r.fora]}, funcoes(d, pasta))
    coefs = {}
    for g, (X, y) in linhas.items():
        if len(y) < MIN_TREINO:
            continue
        A, y = np.array(X), np.array(y)
        mu, sd = A.mean(0), A.std(0)
        mu[0], sd[0] = 0, 1
        sd[sd < 1e-9] = 1
        Z = (A - mu) / sd
        I = np.eye(A.shape[1])
        I[0, 0] = 0
        coefs[g] = (np.linalg.solve(Z.T @ Z + (RIDGE * len(y) + 1e-6) * I, Z.T @ y), mu, sd)
    return coefs


def suspende_amarelo(liga, n, rodada):
    """O n-ésimo amarelo, levado nesta rodada, suspende? Conferido com quem jogou a partida seguinte: La Liga 5 de 146
    jogaram; Premier 0 de 37. Na Champions o 3º amarelo suspendia em 25/26 (2 de 37), mas em 26/27 6 de 7 jogaram:
    lá só o vermelho conta, e o resto fica para a escalação publicada."""
    if liga == "premier":
        return (n == 5 and rodada <= 19) or (n == 10 and rodada <= 32) or n == 15
    return liga != "champions" and n % 5 == 0


def suspensos(dados, r, liga="laliga"):
    """Quem deve cumprir suspensão na rodada r pelos cartões das rodadas anteriores (1 jogo pelo vermelho e pelo amarelo
    que suspende na liga). Só conta se o cartão foi no último jogo do time (se ele já cumpriu, não pega)."""
    ult_time = defaultdict(int)
    hist = defaultdict(list)
    for a in sorted((a for a in dados.atuacoes if a.rodada < r), key=lambda a: a.rodada):
        ult_time[a.time_id] = max(ult_time[a.time_id], a.rodada)
        hist[a.player_id].append(a)
    sus = set()
    for pid, h in hist.items():
        u = h[-1]
        if u.rodada != ult_time[u.time_id]:
            continue
        # amarelos de um jogo em que ele foi expulso (2º amarelo) não contam para o acúmulo, como na Espanha
        amarelos = sum(a.scouts.get("CA", 0) for a in h if not a.scouts.get("CV"))
        if u.scouts.get("CV") or (u.scouts.get("CA") and suspende_amarelo(liga, amarelos, u.rodada)):
            sus.add(pid)
    return sus


def ultima_rodada(dados, r, liga):
    """A rodada r é a última da temporada? Liga de pontos corridos: a de maior número do calendário (já vem inteiro);
    Champions: a da final (o mata-mata só aparece depois do sorteio, então não dá para usar a de maior número)."""
    if P.LIGAS.get(liga, {}).get("rodadas") == "numero":
        return r.numero == max(rr.numero for rr in dados.rodadas)
    return any(j.get("fase") == "Final" for j in r.jogos)


def candidatos(dados, r, pasta, liga="laliga", agora=None):
    """Pontos esperados de cada jogador que deve jogar na rodada r: {posição: [dict]} (melhores primeiro)."""
    # na última rodada da temporada a valorização não serve para nada (não há rodada seguinte para gastar)
    peso_val = 0.0 if ultima_rodada(dados, r, liga) else PESO_VALORIZACAO
    est = P.ler_csv(pasta / "estatisticas_jogadores.csv")
    rod_ev = {j["event_id"]: rr.numero for rr in dados.rodadas for j in [*rr.jogos, *rr.fora]}
    funcao = funcoes(dados, pasta)
    odds = ler_odds(dados, pasta)
    coefs = treinar(dados, r, est, rod_ev, funcao, odds, liga, agora)
    feat = preparar(dados, r.numero, est, rod_ev, funcao, odds)
    if not feat:
        return {}
    jogos = mapa_jogos(r)
    eventos = {j["event_id"] for j in r.jogos}
    esc, publicadas = {}, set()
    for l in P.ler_csv(pasta / "escalacoes_provaveis.csv"):
        if l["event_id"] in eventos:
            esc[int(l["player_id"])] = l["situacao"]
            publicadas.add(int(l["time_id"]))
    ultimos = defaultdict(list)
    for a in sorted((a for a in dados.atuacoes if a.rodada < r.numero), key=lambda a: a.rodada):
        ultimos[a.player_id].append(a.minutos)
    sus = suspensos(dados, r.numero, liga)
    cand = defaultdict(list)
    for pid, j in dados.jogadores.items():
        # "lesionado" do elenco (refeito a cada 72 h) só vale sem escalação publicada, que é mais nova
        if j.time_id not in jogos or (j.lesionado and j.time_id not in publicadas) or pid in sus:
            continue
        p = j.posicao
        if p != "T":
            if j.time_id in publicadas:
                if esc.get(pid) != "titular":
                    continue
            elif sum(1 for m in ultimos[pid][-5:] if m >= 60) < 3:   # jogo sem escalação publicada: titular frequente
                continue
        adv, mando, _ = jogos[j.time_id]
        f = feat(pid, j.time_id, adv, mando)
        if not f:
            continue
        c = coefs.get(GRUPO[p])
        if c:
            b, mu, sd = c
            esp = float(((np.array([1.0] + [f[v] for v in VARIAVEIS]) - mu) / sd) @ b)
        else:
            esp = f["m0"]
        # valorização esperada: a mesma conta do MPV com os pontos esperados (K = 0)
        bruto = P.variacao_bruta(f["preco"], esp, dados.ultimo_jogo.get(pid, 0.0), dados.jogos_disputados.get(pid, 0),
                                 dados.ordem_rodada.get(r.numero, 1), dados.preco_antes_estreia.get(pid),
                                 dados.ultima_variacao.get(pid, 0.0))
        var = P.variacao_preco(f["preco"], bruto)
        cand[p].append({"id": pid, "pos": p, "esp": esp, "preco": f["preco"], "obj": esp + peso_val * var,
                        "tid": j.time_id})
    for p in cand:
        cand[p].sort(key=lambda c: -c["obj"])
        cand[p] = cand[p][:30]
    return cand


def negativo_esperado(m, s):
    """E[max(0, -X)] com X ~ Normal(m, s): quanto o hack do goleiro ganha, em média, ao trocar o negativo por 0."""
    z = m / s
    return s * math.exp(-z * z / 2) / math.sqrt(2 * math.pi) - m * (1 - 0.5 * (1 + math.erf(z / math.sqrt(2))))


def goleiros_fora(dados, r, pasta, liga):
    """{player_id: preço} dos goleiros que com certeza não jogam a rodada r: suspensos pelos cartões, fora na escalação
    publicada, lesionados no elenco sem escalação publicada do time, ou de clube sem jogo na rodada."""
    jogos = mapa_jogos(r)
    eventos = {j["event_id"] for j in r.jogos}
    situacao, publicadas = {}, set()
    for l in P.ler_csv(pasta / "escalacoes_provaveis.csv"):
        if l["event_id"] in eventos:
            situacao[int(l["player_id"])] = l["situacao"]
            publicadas.add(int(l["time_id"]))
    sus = suspensos(dados, r.numero, liga)
    precos = dados.precos.get(r.numero, {})
    fora = {}
    for pid, j in dados.jogadores.items():
        if j.posicao != "G" or not precos.get(pid):
            continue
        if (j.time_id not in jogos or pid in sus or situacao.get(pid) == "fora"
                or (j.lesionado and j.time_id not in publicadas)):
            fora[pid] = precos[pid]
    return fora


def com_hack_goleiro(dados, r, pasta, liga, cand):
    """Os candidatos mais os pares do hack do goleiro: para cada goleiro de verdade, o goleiro "fora" mais barato que
    custe pelo menos o preço dele. O par conta os pontos esperados do de verdade mais o negativo que vira 0, custa o
    preço do de fora e conta no limite de defensores pelo clube do de verdade."""
    fora = sorted((p, pid) for pid, p in goleiros_fora(dados, r, pasta, liga).items())
    gols = [a.pontos for a in dados.atuacoes if a.minutos >= 60 and dados.jogadores.get(a.player_id)
            and dados.jogadores[a.player_id].posicao == "G"]
    if not fora or len(gols) < 30:
        return cand
    s = float(np.std(gols))
    pares = []
    for g in cand.get("G", []):
        b = next(((p, pid) for p, pid in fora if p >= g["preco"] - 1e-9 and pid != g["id"]), None)
        if b:
            ganho = negativo_esperado(g["esp"], s)
            pares.append({**g, "id": ("hack", b[1], g["id"]), "preco": b[0], "esp": g["esp"] + ganho,
                          "obj": g["obj"] + ganho, "hack": (b[1], g["id"])})
    return {**cand, "G": cand.get("G", []) + pares}


def melhor_time(cand, orcamento):
    """(objetivo, formação, titulares) que maximiza o objetivo dentro do orçamento: soma de "obj" (pontos esperados
    + peso x valorização esperada; sem "obj", só os pontos) + o bônus do capitão sobre os pontos esperados."""
    def valor(t):
        return sum(c.get("obj", c["esp"]) for c in t) + (P.MULT_CAPITAO - 1) * max(c["esp"] for c in t if c["pos"] != "T")

    melhor = None
    for fnome, vagas in P.FORMACOES.items():
        slots = [p for p, n in vagas.items() for _ in range(n)]
        if any(sum(1 for s in slots if s == p) > len(cand.get(p, [])) for p in set(slots)):
            continue
        time_ = []
        for p in slots:   # começa com o mais barato de cada vaga e melhora com trocas de 1 e de 2
            time_.append(next(c for c in sorted(cand[p], key=lambda c: c["preco"]) if c not in time_))
        if sum(c["preco"] for c in time_) > orcamento:
            continue
        while True:
            atual, custo, best = valor(time_), sum(c["preco"] for c in time_), None
            for i in range(len(time_)):
                for c in cand[slots[i]]:
                    if c in time_ or custo - time_[i]["preco"] + c["preco"] > orcamento:
                        continue
                    novo = time_[:i] + [c] + time_[i + 1:]
                    if valor(novo) > atual + 1e-9 and (not best or valor(novo) > best[0]):
                        best = (valor(novo), novo)
            for i, k in itertools.combinations(range(len(time_)), 2):
                for c1 in cand[slots[i]]:
                    if c1 in time_:
                        continue
                    for c2 in cand[slots[k]]:
                        if c2 in time_ or c2 is c1:
                            continue
                        if custo - time_[i]["preco"] - time_[k]["preco"] + c1["preco"] + c2["preco"] > orcamento:
                            continue
                        novo = list(time_)
                        novo[i], novo[k] = c1, c2
                        v = valor(novo)
                        if v > atual + 1e-9 and (not best or v > best[0]):
                            best = (v, novo)
            if not best:
                break
            time_ = best[1]
        if not melhor or valor(time_) > melhor[0]:
            melhor = (valor(time_), fnome, time_)
    return melhor


def melhor_time_exato(cand, orcamento, limite=None):
    """O mesmo que melhor_time, mas exato (programação inteira, scipy): formação, orçamento e capitão de uma vez.
    ~0,3 s por time (a busca por trocas leva ~7 s e ficava ~0,2 ponto esperado abaixo do ótimo).
    limite: defensores (G/L/Z) do mesmo clube (padrão: MAX_DEFENSORES_POR_TIME)."""
    import numpy as np
    from scipy.optimize import milp, LinearConstraint, Bounds
    todos = [c for p in cand for c in cand[p]]
    n = len(todos); forms = list(P.FORMACOES.items()); F = len(forms)
    jog = [i for i, c in enumerate(todos) if c["pos"] != "T" and not c.get("hack")]   # o par do hack não é capitão
    nv = n + len(jog) + F                      # x (titular), cap (capitão), f (formação)
    obj = np.zeros(nv)
    for i, c in enumerate(todos): obj[i] = -c.get("obj", c["esp"])
    for k, i in enumerate(jog): obj[n + k] = -(P.MULT_CAPITAO - 1) * todos[i]["esp"]
    A, lo, hi = [], [], []
    def linha(): return np.zeros(nv)
    r = linha(); r[n + len(jog):] = 1; A.append(r); lo.append(1); hi.append(1)          # uma formação
    for p in "GLZMAT":
        r = linha()
        for i, c in enumerate(todos):
            if c["pos"] == p: r[i] = 1
        for k, (_, vagas) in enumerate(forms): r[n + len(jog) + k] = -vagas.get(p, 0)
        A.append(r); lo.append(0); hi.append(0)
    r = linha()
    for i, c in enumerate(todos): r[i] = c["preco"]
    A.append(r); lo.append(-np.inf); hi.append(orcamento)
    r = linha(); r[n:n + len(jog)] = 1; A.append(r); lo.append(1); hi.append(1)          # um capitão
    for k, i in enumerate(jog):                                                        # capitão é titular
        r = linha(); r[n + k] = 1; r[i] = -1; A.append(r); lo.append(-np.inf); hi.append(0)
    for t in {c.get("tid") for c in todos} - {None}:                                   # defensores por clube
        r = linha()
        for i, c in enumerate(todos):
            if c.get("tid") == t and c["pos"] in "GLZ":
                r[i] = 1
        A.append(r); lo.append(-np.inf); hi.append(limite or MAX_DEFENSORES_POR_TIME)
    res = milp(obj, constraints=LinearConstraint(np.array(A), lo, hi), integrality=np.ones(nv), bounds=Bounds(0, 1))
    if not res.success: return None
    x = res.x
    titulares = [todos[i] for i in range(n) if x[i] > 0.5]
    f = forms[int(np.argmax(x[n + len(jog):]))][0]
    return (-res.fun, f, titulares)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--liga", default="laliga", choices=list(P.LIGAS))
    ap.add_argument("--agora", help='simular outra data, "AAAA-MM-DD HH:MM" (teste)')
    ap.add_argument("--times", help="outro arquivo de times (teste)")
    args = ap.parse_args()
    cfg = P.LIGAS[args.liga]
    pasta = P.RAIZ / cfg["dados"]
    agora = datetime.strptime(args.agora, "%Y-%m-%d %H:%M") if args.agora else None
    dados = P.carregar(pasta, agora, liga=args.liga)
    C._pedido.arquivo_times = Path(args.times) if args.times else P.RAIZ / cfg["times"]
    r = dados.rodada_aberta()
    if not r:
        print(f"{NOME_TIME}: mercado fechado na {cfg['nome']}, nada a fazer")
        return 0
    times = C.ler_times()
    time_ = times.get(NOME_TIME, {"escalacoes": {}})
    orcamento = C.patrimonio(dados, time_, r.numero)
    cand = candidatos(dados, r, pasta, args.liga, agora)
    if not cand:
        print(f"{NOME_TIME}: ainda sem jogos para prever a rodada {r.numero}", file=sys.stderr)
        return 1
    poucos = len(mapa_jogos(r)) <= CLUBES_SEM_LIMITE
    try:
        cand_x = com_hack_goleiro(dados, r, pasta, args.liga, cand) if HACK_GOLEIRO else cand
        res = melhor_time_exato(cand_x, orcamento, 11 if poucos else None)
        if not res and not poucos:            # não coube com o limite de defensores: tenta sem ele
            res = melhor_time_exato(cand_x, orcamento, 11)
    except ImportError:                       # sem scipy: busca por trocas
        res = melhor_time(cand, orcamento)
    if not res:
        print(f"{NOME_TIME}: não achei escalação possível na rodada {r.numero}", file=sys.stderr)
        return 1
    _, formacao, titulares = res
    esperado = sum(c["esp"] for c in titulares) + (P.MULT_CAPITAO - 1) * max(c["esp"] for c in titulares
                                                                           if c["pos"] != "T" and not c.get("hack"))
    capitao = max((c for c in titulares if c["pos"] != "T" and not c.get("hack")), key=lambda c: c["esp"])["id"]
    hack = next((c["hack"] for c in titulares if c.get("hack")), None)
    reservas, luxo = {}, None
    if hack:                                  # titular = o goleiro que não joga; o de verdade fica de reserva
        titulares = [{**c, "id": hack[0]} if c.get("hack") else c for c in titulares]
        reservas["G"] = hack[1]
    ids = [c["id"] for c in titulares]
    for p in sorted({c["pos"] for c in titulares if c["pos"] != "T"}, key="GLZMA".index):
        if p in reservas:
            continue
        teto = min(c["preco"] for c in titulares if c["pos"] == p)
        rv = next((c for c in cand[p] if c["id"] not in ids and c["preco"] <= teto + 1e-9), None)
        if rv:
            reservas[p] = rv["id"]
            if luxo is None or rv["esp"] > luxo[1]:
                luxo = (rv["id"], rv["esp"])
    res = C.salvar_escalacao(dados, NOME_TIME, formacao, capitao, ids, reservas, luxo[0] if luxo else None)
    # só o resumo: a escalação do Claude FC é segredo
    print(f"{NOME_TIME} ({cfg['nome']}): escalação da rodada {res['rodada']} salva (custo C$ {res['custo']:.2f} de "
          f"C$ {res['patrimonio']:.2f}; {len(reservas)} reservas; esperado {esperado:.1f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
