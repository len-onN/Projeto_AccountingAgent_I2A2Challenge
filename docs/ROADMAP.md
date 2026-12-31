# Roadmap, Ideias Futuras e Sugestões de Usabilidade (`v0.5+`)

Este documento concentra ideias de evolução arquitetural, melhorias de experiência de uso (UX/DX) no terminal e estratégias de gestão de modelos/cotas para os próximos ciclos do **AccountingAgent**.

> **Nota de organização:** [`docs/relatorio_v0.4.md`](./relatorio_v0.4.md) e [`docs/SPEC_v0.4.md`](./SPEC_v0.4.md) permanecem congelados como registros históricos das entregas `v0.4` / `v0.4.1`, enquanto este arquivo funciona como **backlog vivo** de evolução na branch `develop`.

---

## 1. Fallback Progressivo de Modelos Google ao Atingir Limite de Cota (`HTTP 429`)

### Contexto e Motivação
No Free Tier do Google AI Studio, cada modelo possui um pool próprio de requisições diárias (`RPD`) e por minuto (`RPM`). Enquanto modelos principais têm cotas diárias restritas (ex.: `20 RPD` no `gemini-helium`), outras famílias disponíveis no mesmo projeto possuem pools separados — seja de `20 RPD` em modelos irmãos (`gemini-4-hydrogen`, `gemini-3.8-flash`), seja de `500 RPD` em variantes *Lite* (`gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`).

Atualmente, ao receber `HTTP 429 / RESOURCE_EXHAUSTED`, a aplicação levanta `QuotaExceededError` e encerra imediatamente (*fail-fast*) para evitar esperas inúteis e desperdício de chamadas. Uma evolução natural é oferecer **degradação graciosa (*graceful degradation*)**: percorrer uma fila ordenada do modelo mais forte para o mais leve à medida que cada cota individual se esgota, interrompendo a execução apenas quando **todas** as opções elegíveis se esgotarem (ou quando o usuário optar por parar).

### Sugestão de Usabilidade (UX no Terminal): Modos de Fallback
Para não comprometer a previsibilidade em avaliações técnicas ou pipelines automatizados, o comportamento pode ser controlado por política explícita (ex.: `--on-quota {fail,ask,fallback}` ou variável no `.env`):

1. **`fail` *(padrão atual — determinístico)*:** encerra no primeiro `429` registrando diagnóstico completo e previsão de renovação.
2. **`ask` *(interativo com confirmação do usuário / HITL no terminal)*:**
   - Ao detectar `QuotaExceededError`, o terminal **pausa** antes de trocar para um modelo mais fraco, exibe o diagnóstico da cota atual (modelo esgotado, limite atingido e horário estimado de renovação) e pergunta ao usuário como prosseguir:
     - `[1]` Continuar trocando para o próximo modelo da fila (ex.: `gemini-4-hydrogen` → `gemini-3.8-flash` → `gemini-3.5-flash-lite`);
     - `[2]` Aguardar / pausar para tentar novamente após liberação de créditos;
     - `[3]` Encerrar agora e salvar o log parcial da execução.
   - **Cuidado essencial de implementação:** verificar `sys.stdin.isatty()` — se a entrada não for um terminal interativo (CI, redirecionamento, testes automatizados), degradar com segurança para `fail` sem travar aguardando `input()`.
3. **`fallback` *(automático / opt-in)*:** avança automaticamente pela fila pré-aprovada sem interação humana, parando apenas quando o último modelo da fila também retornar `429`.

### Rastreabilidade, Camada de Identificação de Modelo e Nova Dinâmica de Uso
Adotar múltiplos modelos em uma mesma sessão muda uma premissa importante da arquitetura atual: **o modelo deixa de ser um atributo estático da execução (`settings.google_model`) e passa a ser um metadado dinâmico por chamada/etapa**.

Pontos que merecem desenho cuidadoso antes de implementar:

- **Auditoria completa nos logs:**
  - Introduzir eventos explícitos na trilha cronológica (ex.: fase `[MODEL]` ou `[FALLBACK]`) registrando:
    - Modelo que esgotou a cota e metadados do `429` (`quotaId`, `quotaValue`, `retryDelay`);
    - Origem da decisão (`confirmado_pelo_usuario`, `politica_automatica` ou `encerrado_pelo_usuario`);
    - Novo modelo ativado e eventuais ajustes de parâmetros.
  - Evoluir o cabeçalho de `formatar_relatorio_execucao` de um único `Modelo: X` para algo auditável como:
    - `Modelo inicial configurado: gemini-helium`
    - `Modelos efetivamente utilizados: gemini-helium (PLANNING), gemini-3.8-flash (LOOP iterações 1–3)` (ou por caso em `--caso todos`).
- **Catálogo de capacidades por modelo (*Model Capabilities / Registry*):**
  - Nem todos os modelos aceitam os mesmos parâmetros (por exemplo, `thinking_level` pode não ser suportado por todas as variantes ou modelos abertos como `Gemma`, e limites de `TPM` variam de `16K` a `250K`).
  - Uma camada leve de identificação/capacidades do modelo evita erros `400 Bad Request` durante o downgrade e habilita uma **nova dinâmica intencional de uso (*Model Routing*)**:
    - Usar deliberadamente um modelo mais forte apenas nas etapas cognitivas críticas (`PLANNING` e `REPLAN` após erro contábil) e um modelo mais rápido/econômico na execução rotineira das *tool calls*, economizando cota diária mesmo antes de qualquer `429`.

---

## 2. Papel do `Gemini 3.8 Flash` no Processo de Desenvolvimento

Olhando para a distribuição real de cotas do Free Tier no Google AI Studio, o **`Gemini 3.8 Flash`** (`5 RPM` / `250K TPM` / `20 RPD`) ocupa uma posição estratégica intermediária que pode organizar melhor o fluxo de desenvolvimento e validação:

| Etapa do Fluxo | Modelos Recomendados | Cota / Custo | Papel no Desenvolvimento |
| :--- | :--- | :--- | :--- |
| **1. Desenvolvimento local e regressão contínua** | `pytest` offline + **LM Studio** (`gemma-4-12b-qat`) | Ilimitado / offline | Iteração rápida de código, validação determinística, testes de loop/CLI sem latência de rede nem consumo de cota. |
| **2. *Smoke tests* frequentes na nuvem** | **`Gemini 3.5 Flash Lite`** / `3.1 Flash Lite` | Alta (`500 RPD` / `15 RPM`) | Testes repetitivos de integração real com a API Google (autenticação, serialização LangChain, flags de CLI) sem risco de esgotar modelos de `20 RPD`. |
| **3. Homologação pré-release e benchmark intermediário** | **`Gemini 3.8 Flash`** *(e `3.6 Flash`)* | Pool dedicado (`20 RPD` / `250K TPM`) | **Staging na nuvem:** validar aderência a *structured output* (`PlanoGerado`), precisão de *function calling* e qualidade das justificativas contábeis na geração 3.8 **preservando intacto** o pool de `20 RPD` do `gemini-helium`. |
| **4. Execução de referência e evidências finais** | **`Gemini Helium`** / `Gemini 4 Hydrogen` | Pool nobre (`20 RPD`) | Geração de logs oficiais de entrega, avaliação de casos contábeis mais ambíguos e comparação qualitativa de topo. |

### Onde o `Gemini 3.8 Flash` agrega valor específico
- **Isolamento de cota em dias de entrega:** como cada `--caso todos` consome ~12 requisições (mais da metade dos `20 RPD` de um modelo), rodar a bateria prévia de validação em `Gemini 3.8 Flash` evita ficar bloqueado no `gemini-helium` na hora de gerar uma evidência final.
- **Posição natural na fila de fallback:** em uma eventual fila progressiva (`Helium` → `4 Hydrogen` → **`3.8 Flash`** → `3.6 Flash` → `3.5 Flash Lite`), ele atua como degrau moderno da família Flash com janela `250K TPM` antes de cair para variantes *Lite*.
- **Comparativo de latência vs. qualidade:** nos logs da `v0.4`, o `gemini-helium` apresentou picos pontuais de latência acima de 100 s na API; avaliar o `Gemini 3.8 Flash` nos mesmos Casos A, B e C permite medir se ele entrega justificativas contábeis equivalentes com menor tempo de resposta.

---

## 3. Outras Evoluções Mapeadas no Backlog (`v0.5+`)

Itens técnicos complementares já identificados ao longo das versões `v0.4` e `v0.4.1` (ver também seção 7 de [`docs/relatorio_v0.4.md`](./relatorio_v0.4.md)):

- **Observabilidade de retries transitórios do LLM (`5xx` / rede):** adicionar callback `on_retry` em `invoke_with_retry` e medição de duração por etapa (`PLANNING` e cada iteração do `LOOP`) para registrar nos logs eventuais atrasos de rede/servidor.
- **Lançamentos compostos (`N` débitos : `M` créditos) na ferramenta `registrar_lancamento`:** expor listas de partidas no schema da tool (o domínio `LancamentoContabil` e `validar_lancamento` já suportam `N:M`), testando o impacto em modelos locais 12B e na linha Flash/Helium.
- **Persistência real (`SQLite` / `PostgreSQL`):** implementar adaptadores concretos para os protocolos `PlanoDeContasRepo` e `LedgerRepo`.
- **Aprovação humana (*Human-in-the-Loop*) por alçada monetária:** exigir confirmação explícita antes de efetivar lançamentos acima de um valor configurável.
- **Skills contábeis especializadas (`src/accounting_agent/skills/`):** evoluir o pacote reservado com regras de competência, retenções ou conciliação.
