# Arquitetura de Integração com APIs Esportivas

## Visão Geral

Este documento descreve a integração com APIs de telemetria esportiva para ingestão de dados em tempo real e históricos.

---

## Sportmonks (Provedor Principal)

### Configuração

- Base URL: `https://api.sportmonks.com/v3/football`
- Autenticação: Token via header `Authorization`
- Rate limit: Conforme plano contratado
- Variável de ambiente: `SPORTMONKS_API_TOKEN`

### Endpoints Utilizados

| Endpoint | Uso |
|----------|-----|
| `/fixtures` | Partidas agendadas e resultados |
| `/standings` | Classificações de grupos/ligas |
| `/teams` | Metadados de seleções |
| `/players` | Estatísticas individuais |
| `/odds/pre-match` | Probabilidades pré-jogo |
| `/predictions` | xG e métricas preditivas |

### Tratamento de Erros

- Retry com backoff exponencial (máx. 3 tentativas)
- Cache local de respostas com TTL configurável
- Fallback para dados estáticos quando API indisponível

---

## Schema de Chaves Compostas

Para evitar fragmentação de IDs de jogadores entre clubes e seleções:

```
PRIMARY KEY (player_id, team_id, season, competition)
```

Isso garante que as estatísticas de um jogador na seleção nacional não se misturem com dados de seu clube.

---

## Alternativas

### API-Football (via RapidAPI)

- Custo menor, cobertura ampla (~900 ligas)
- Menor precisão em dados de lesões/última hora
- Usar como fallback ou para validação cruzada

### Football-Data.org

- Gratuita, apenas ligas de elite
- Atualizações em lote (pós-jogo)
- Ideal para prototipagem e testes acadêmicos

---

## MCP Integration (Futuro)

Servidores MCP permitem que o Claude Code acesse APIs diretamente via JSON-RPC 2.0, eliminando a necessidade de scripts intermediários para consultas ad-hoc.

Servidor recomendado: `mrbridge/espn-mcp-server` para placares ao vivo e posições em ligas.
