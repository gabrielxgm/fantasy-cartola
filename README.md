# Fantasy da Champions, La Liga, Premier League e Série A (estilo Cartola)

Fantasy game pessoal da UEFA Champions League, da La Liga, da Premier League e da Série A italiana, com as regras do Cartola FC: scouts e pesos, capitão,
banco de reservas e reserva de luxo, técnico, mercado que fecha no primeiro jogo da rodada e valorização dos jogadores.
Roda num PC de casa, e os amigos jogam pela VPN (ex.: Tailscale), cada um com a sua conta e um time em cada liga.

- `coletor.py`: coletor modelo, com as buscas vazias para você escolher de onde vêm os dados.
- `pontuacao.py`: regras do jogo (pontuação, rodadas, preço inicial e valorização).
- `cartola.py`: linha de comando (mercado, escalar, time, ranking).
- `servidor.py` + `web/`: interface web local, com contas para os amigos jogarem por VPN.
- `servidor_automatico.py`: sobe o servidor quando o Windows liga e o reinicia se cair.
- `claude_fc.py`: "Claude FC", um time do computador que escala sozinho e disputa o ranking.
- `odds.py`: odds dos jogos viram gols esperados, usados pelo Claude FC (La Liga, Premier League e Série A pelo football-data.co.uk;
  Champions pela the-odds-api.com, com chave própria em `chave_odds.txt`).
- `odds_jogador.py`: guarda as odds de cada jogador marcar (the-odds-api.com), para comparar com o modelo; não entra nele.

## O que tem no site

- **Visão geral**: rodada e fechamento do mercado, posição, pontos e patrimônio do seu time, alertas de quem não
  deve jogar (com o mercado aberto) ou capitão, maior e menor pontuador (com a rodada em andamento), topo do ranking
  e destaques da última rodada.
- **Escalação**: campo com as formações do Cartola, banco com um reserva por posição e reserva de luxo; contorno na
  cor da situação (provável, dúvida, lesionado, suspenso, nulo) e, com a rodada rolando, os pontos de cada um e as
  trocas do banco (o reserva que entrou fica no lugar do titular, com seta); ao lado da pontuação, quanto o time
  valoriza na rodada (estimativa com os pontos de agora).
- **Mercado**: preço, variação, MPV (mínimo para valorizar), média, última pontuação e próximo jogo, com filtros.
- **Pontuação**, **Ranking**, **Perfil** (gráfico dos pontos por rodada, histórico de escalação e resumo de cada rodada) e **Rodadas** (jogos e
  resumo de cada jogo com a pontuação de cada jogador).
- **Parciais ao vivo**: pontos provisórios dos jogos em andamento, com bolinha vermelha enquanto o jogo rola.
- App instalável no celular (PWA).
- **Pouco dado móvel**: fotos e escudos em WebP reduzido, baixados uma vez só por página aberta e guardados só na
  memória (nada fica gravado no aparelho); respostas da API com ETag (sem mudança, volta um 304 de poucos bytes);
  trocar de liga não recarrega a página; botão "Economia de dados" no cabeçalho, que tira todas as imagens.

## Como rodar

Primeiro, preencha a classe `Fonte` do `coletor.py` com a fonte de dados que você escolher (uma API, um site,
arquivos...) e rode `python coletor.py`. Ele grava os CSVs (UTF-8 com BOM) que o jogo lê da pasta `dados_champions/`
(e, para o preço inicial, a temporada anterior em `dados_champions_2526/`, no mesmo formato):

| Arquivo | Colunas principais |
|---|---|
| `partidas.csv` | `event_id, data, fase, rodada, status, mandante_id, mandante, visitante_id, visitante, gols_mandante, gols_visitante` |
| `estatisticas_jogadores.csv` | uma linha por jogador por jogo: `event_id, data, time_id, player_id, jogador, posicao, titular, minutesPlayed, goals, goalAssist, ...` |
| `elencos.csv` | `time_id, time, player_id, jogador, posicao, posicao_detalhada, valor_mercado_eur, lesionado, pais` |
| `tecnicos.csv`, `tecnicos_jogos.csv` | técnico atual de cada clube e de cada jogo |
| `escalacoes_provaveis.csv` | escalações prováveis dos próximos jogos (opcional) |
| `partidas_ao_vivo.csv`, `estatisticas_ao_vivo.csv` | parciais dos jogos em andamento, mesmas colunas de `partidas.csv` (+ `atualizado_em`) e `estatisticas_jogadores.csv` (opcional) |

Parciais: se esses dois arquivos existirem, os jogos ainda não encerrados no `partidas.csv` aparecem com pontos
provisórios (campo, ficha, ranking e aba Pontuação). Eles não mudam média, preço nem valorização. Com eles, o
reserva já entra no lugar do titular que não vai mais pontuar se estiver com mais de 0 no momento (a troca desfaz
se ele cair para 0 ou menos); a reserva de luxo espera o resultado oficial.

Outras ligas: `LIGAS`, no topo do `pontuacao.py`, define cada modo (Champions por padrão, La Liga, Premier League e
Série A), com a pasta de dados e o arquivo de times de cada um. O site tem um seletor de liga, e a mesma conta tem um
time em cada liga. Liga com `em_preparo` não aparece no site até os dados estarem prontos.
Champions agrupa as rodadas por data; liga de pontos corridos usa a coluna `rodada` do `partidas.csv`.
`valendo_desde` faz a liga começar no meio de uma rodada, e `jogos_fora` (ids de jogos) tira um jogo do fantasy:
ele não dá pontos nem fecha o mercado.

```bash
python coletor.py                        # gera os CSVs com a sua fonte de dados
python cartola.py rodadas                # status das rodadas e do mercado
python cartola.py mercado --pos M        # jogadores com preço, média e próximo jogo
python cartola.py regras                 # regras de pontuação e valorização
python servidor.py                       # interface web em http://localhost:8000
python servidor.py --host IP_DA_VPN      # para os amigos acessarem pela VPN (ex.: Tailscale)
python servidor.py --host IP --cert site.crt --chave site.key --nome NOME   # com HTTPS (ex.: certificado do Tailscale)
python cartola.py --liga laliga ranking  # linha de comando em outra liga
```

Time do computador: `claude_fc.py` escala sozinho o time "Claude FC" na rodada aberta (padrão: La Liga; joga as quatro ligas), com um
modelo de pontos esperados treinado nas rodadas já encerradas: forma do jogador em cada scout, o que o adversário
cede à função dele, chance de sair sem sofrer gol, xG/xA, preço e valorização esperada (precisa de `numpy`; `scipy`
deixa a escolha exata). Com o `odds.csv` (opcional, `python odds.py --liga laliga`, precisa de `scipy`), os gols esperados
misturam o modelo com as odds de antes do jogo. Quando compensa, usa o "hack do goleiro": um goleiro que com certeza não
joga (suspenso ou lesionado) como titular e o de verdade no banco, que só entra se pontuar mais de 0. Cada ideia nova passa antes por um teste rodada a rodada em duas temporadas. O script não mostra a escalação, só que salvou: `python claude_fc.py [--liga champions]`.

Variáveis opcionais: `FANTASY_FUSO` (fuso das datas, padrão o do sistema) e `FANTASY_IP` (IP para o
`servidor_automatico.py`, padrão o do Tailscale).

Fonte dos dados no rodapé do site: crie `fonte_dados.txt` com o nome na 1ª linha e o endereço na 2ª
(ou a variável `FANTASY_FONTE_DADOS="Nome|https://site"`). Sem isso, aparece "fonte configurada no coletor".

Projeto pessoal, sem fins comerciais e sem ligação com a UEFA, a LaLiga, a Premier League, a Lega Serie A, o SofaScore ou a Globo. Os dados
e as imagens não fazem parte deste repositório.

## Créditos

- Na versão usada pelo autor, os dados dos jogos, jogadores, escalações e imagens vêm do
  [SofaScore](https://www.sofascore.com) (o coletor dessa fonte não está neste repositório).
- Odds dos jogos: [football-data.co.uk](https://www.football-data.co.uk) e [The Odds API](https://the-odds-api.com).
- Scouts, pontuação e regras inspirados no [Cartola](https://cartola.globo.com) (Globo).
- Fórmula de valorização ajustada com os dados do mercado do Cartola salvos rodada a rodada pelo projeto
  [caRtola](https://github.com/henriquepgomide/caRtola) (henriquepgomide/caRtola, licença MIT).

## Licença

MIT, veja `LICENSE`.
