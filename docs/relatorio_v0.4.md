# Relatório Oficial — AccountingAgent 0.4

> **Ciclo 1: Planning e Execução** · Curso *Engenharia de Agentes em Produção* (I2A2 Brasil)  
> Especificação técnica consolidada: [docs/SPEC_v0.4.md](./SPEC_v0.4.md) · Logs completos: [docs/logs/](./logs/)

---

## 1. Identificação

| Campo | Informação |
| :--- | :--- |
| **Nome** | Lenon Fernandes Philippi |
| **E-mail de inscrição** | lenonphilippi@gmail.com |
| **Repositório GitHub** | https://github.com/len-onN/Projeto_AccountingAgent_I2A2Challenge |
| **Versão / Tag entregue** | `AccountingAgent 0.4` · Tag base `v0.4` · Patch `v0.4.1` (`hotfix/amount-grounding`) |
| **Branch de preparação** | `release/v0.4` (originada de `develop`) |
| **Framework e modelos validados** | Python 3.12 + LangChain · **Google AI Studio (`gemini-helium`, `thinking_level=minimal`)** e **LM Studio local (`google/gemma-4-12b-qat`)** |

---

## 2. Operação resolvida

Foram resolvidas e validadas as **3 operações do desafio** — a obrigatória (**A**) e ambas as opcionais (**B** e **C**) — comprovando generalização do fluxo em dois provedores reais distintos:

| Caso | Tipo | Texto exato de entrada | Lançamento esperado |
| :---: | :---: | :--- | :--- |
| **A** | Obrigatória | `"Pagamento do aluguel do escritório referente a novembro de 2026, no valor de R$ 2.500,00, por transferência bancária."` | **D** `4.1.2` (Despesa com aluguel) / **C** `1.1.2` (Bancos conta movimento) · **R$ 2.500,00** |
| **B** | Opcional | `"Compra de material de escritório à vista, no valor de R$ 480,00, paga em dinheiro."` | **D** `4.1.1` (Despesa com material de escritório) / **C** `1.1.1` (Caixa) · **R$ 480,00** |
| **C** | Opcional | `"Recebimento de R$ 1.200,00 de um cliente, referente a uma duplicata, depositado na conta bancária."` | **D** `1.1.2` (Bancos conta movimento) / **C** `1.1.3` (Clientes — duplicatas a receber) · **R$ 1.200,00** |

> **Regra de isolamento do domínio:** nenhum código ou nome de conta do plano oficial consta nos prompts do planejador ou do executor. Todas as contas são descobertas exclusivamente via ferramenta `consultar_plano_de_contas`.

---

## 3. O plano do agente

Antes de executar qualquer ferramenta, o agente entra na **Fase 1 (`PLANNING`)**, invocando `gerar_plano(operacao, llm, settings)` (`src/accounting_agent/agents/planner.py`).

### Separação entre DTO do LLM e estado mutável

- **`PlanoGerado` / `EtapaPlanejada`** (`src/accounting_agent/agents/schemas.py`): schema enxuto enviado ao LLM contendo apenas `objetivo_resumido` e `etapas` (`ordem`, `descricao`, `ferramenta_prevista`).
  - Um validador `mode="before"` em `ferramenta_prevista` normaliza valores vazios, `"nenhuma"`, `"null"`, `"finalizar"`, `"resposta_final"` ou nomes desconhecidos para `None`, evitando falhas com modelos locais 12B.
- **`PlanoExecucao` / `EtapaPlano`**: estado gerenciado deterministicamente pelo orquestrador. `PlanoExecucao.from_gerado(gerado)` **renumera as etapas de `1..N`** e **força `status="pendente"`**, impedindo o LLM de pré-marcar etapas como concluídas.

### Como o plano é gerado (com fallback resiliente)

1. A entrada do usuário é delimitada como dado em `<operacao>...</operacao>` (mitigação contra *prompt injection*) com `PROMPT_PLANEJADOR` conciso (~100 tokens).
2. Tenta-se saída estruturada via `build_structured_llm(llm, PlanoGerado, settings)` (`GoogleGeminiStrategy` usa `with_structured_output(schema)`; `LMStudioStrategy` usa `with_structured_output(schema, method="json_schema")`), protegida por `invoke_with_retry`.
3. **Fallback defensivo:** se o *structured output* falhar, o planner realiza 1 chamada adicional solicitando JSON puro compatível com `PlanoGerado`, remove blocos de pensamento (`<think>...</think>`, `<|channel>thought...<channel|>`, `<|thought|>...<|/thought|>`) via `extract_text`, extrai o objeto JSON balanceado sem cercas Markdown via `extract_json_object`, valida com `PlanoGerado.model_validate_json` e converte via `PlanoExecucao.from_gerado`.
4. O plano completo é emitido no log (`[PLANNING]`) **antes** da iteração 1 do loop.

### Etapas padrão, ordem e motivo

1. **Consultar o plano de contas (`consultar_plano_de_contas`)** — primeiro passo obrigatório para descobrir códigos e nomes reais sem alucinação; recomenda-se omitir `termo` para recuperar todas as 7 contas em uma única consulta (economizando iterações e tokens).
2. **Registrar o lançamento (`registrar_lancamento`)** — depende dos códigos retornados na etapa 1 para aplicar partidas dobradas balanceadas e acionar a validação determinística.
3. **Apresentar confirmação final (`ferramenta_prevista = None`)** — só é alcançada após o gate determinístico confirmar que existe um lançamento novo e válido registrado nesta execução.

### Atualização de estado e reação a falhas (`REPLAN`)

- Cada chamada de ferramenta `nome` atualiza a etapa correspondente (`status = "concluida"` em sucesso, `"ajustada"` em erro); o fallback por `ferramenta_prevista is None` considera apenas `plano.etapas[:-1]` para não marcar prematuramente a etapa de resposta final como concluída durante chamadas repetidas de consulta.
- Quando uma ferramenta retorna `status="error"` (ou `invalid_tool_calls`), o erro é devolvido como `ToolMessage` e um evento **`[REPLAN]`** é registrado, orientando a autocorreção do modelo na iteração seguinte.
- Caso o loop seja interrompido (`sem_progresso`, `erros_repetidos` ou `limite_de_iteracoes`), todas as etapas ainda abertas são marcadas como `"falhou"`.

---

## 4. Execução

### Ferramentas criadas (`src/accounting_agent/tools/accounting_tools.py`)

Ambas configuradas explicitamente com `handle_tool_error=False` e `handle_validation_error=False`, sendo executadas exclusivamente por `executar_com_seguranca` (`src/accounting_agent/tools/executor.py`):

| Ferramenta | Entrada (Schema Pydantic) | Saída | Falhas tratadas |
| :--- | :--- | :--- | :--- |
| **`consultar_plano_de_contas`** | `termo: Optional[str] = None` (se vazio, `"todos"` ou `"*"`, lista todas as 7 contas) | Linhas `codigo \| nome \| grupo` (ex.: `4.1.2 \| Despesa com aluguel \| Despesa`) | `ErroFerramenta` (busca sem resultado) e `ErroTransitorio` (sujeito a retry com backoff) |
| **`registrar_lancamento`** | `debito: str` (`^\d\.\d\.\d$`), `credito: str` (`^\d\.\d\.\d$`), `valor_debito: float` (`> 0`), `valor_credito: float` (`> 0`), `historico: str` (`>= 5`), `justificativa: str` (`>= 5`) | Confirmação textual com ID, conta debitada/creditada + nome, valores em R$, histórico e justificativa | `ValidationError` (pré-validação explícita), `ErroFerramenta` (violações contábeis retornadas como observação corretiva) |

*(Os valores `valor_debito` e `valor_credito` são separados na interface para manter o JSON Schema simples e compatível com modelos locais 12B e exercitar a verificação determinística de igualdade em `Decimal(str(...))`.)*

### Funcionamento do Agent Loop (`src/accounting_agent/agents/accounting_agent.py`)

- **Limites configurados:** `MAX_ITERATIONS = 8`, `MAX_CONSECUTIVE_ERRORS = 3`, `TOOL_MAX_RETRIES = 3`, `TOOL_RETRY_BASE_DELAY = 0.2s`, `LLM_MAX_RETRIES = 3`, `LLM_RETRY_BASE_DELAY = 1.0s`.
- **Isolamento por execução:** `logs` é local à chamada `executar(operacao)` e `contagem_inicial = self.ledger.contar()` garante que o gate final valide apenas lançamentos criados na execução corrente.
- **Executor seguro (`executar_com_seguranca`):** nunca deixa exceções derrubarem o loop — sempre devolve `ToolMessage`:
  1. Ferramenta inexistente → `status="error"` listando disponíveis.
  2. Pré-validação explícita de `args_schema.model_validate(...)` → resumo campo a campo.
  3. `ErroFerramenta` → erro previsível devolvido para autocorreção (`REPLAN`).
  4. `ErroTransitorio` → retry com backoff exponencial `base_delay * (2 ** (tentativa - 1))`, emitindo callback `on_retry` no log `[TOOL]`.
  5. Exceção inesperada → mensagem segura sem vazar *stack trace*.
- **Proteções do loop e critérios de encerramento (`MotivoParada`):**
  - `lancamento_registrado_e_validado`: quando o modelo responde sem `tool_calls` nem `invalid_tool_calls`, o **gate determinístico** verifica se `ledger.contar() > contagem_inicial` e reexecuta `validar_lancamento(...)`. Se não houver lançamento novo válido, bloqueia o encerramento prematuro e injeta `AIMessage(content=texto_ai or "(tentativa de encerramento sem chamada de ferramenta)")` (**proteção anti-HTTP-400 do Gemini**) seguida de `HumanMessage` corretiva.
  - `sem_progresso`: detecta repetição idêntica de chamadas usando assinatura canônica `tuple((name, json.dumps(args, sort_keys=True)))` — independe da ordem das chaves no JSON.
  - `erros_repetidos`: interrompe ao atingir `max_consecutive_errors` voltas consecutivas com erro (incluindo `invalid_tool_calls` e encerramentos prematuros).
  - `limite_de_iteracoes`: interrompe após `max_iterations` voltas sem encerramento validado.
  - `falha_no_planejamento` e `falha_na_chamada_llm`: encerramento controlado com `status="erro"`.

---

## 5. Resultado

### Comparativo dos lançamentos gerados (6/6 corretos)

| Caso | Provedor / Modelo | ID | Débito | Crédito | Valor (D = C) | Iter. | Tempo do loop* | Status |
| :---: | :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **A** | `google` / `gemini-helium` | `#1` | `4.1.2` Despesa com aluguel | `1.1.2` Bancos conta movimento | R$ 2.500,00 | 3 | ~3m05s (185,0 s) | `concluido` |
| **A** | `lmstudio` / `google/gemma-4-12b-qat` | `#1` | `4.1.2` Despesa com aluguel | `1.1.2` Bancos conta movimento | R$ 2.500,00 | 3 | ~20,8 s | `concluido` |
| **B** | `google` / `gemini-helium` | `#2` | `4.1.1` Despesa com material de escritório | `1.1.1` Caixa | R$ 480,00 | 3 | ~1m53s (113,3 s) | `concluido` |
| **B** | `lmstudio` / `google/gemma-4-12b-qat` | `#2` | `4.1.1` Despesa com material de escritório | `1.1.1` Caixa | R$ 480,00 | 3 | ~13,9 s | `concluido` |
| **C** | `google` / `gemini-helium` | `#3` | `1.1.2` Bancos conta movimento | `1.1.3` Clientes (duplicatas a receber) | R$ 1.200,00 | 3 | ~3m00s (180,0 s) | `concluido` |
| **C** | `lmstudio` / `google/gemma-4-12b-qat` | `#3` | `1.1.2` Bancos conta movimento | `1.1.3` Clientes (duplicatas a receber) | R$ 1.200,00 | 3 | ~21,6 s | `concluido` |
| **A (retry)** | `google` / `gemini-helium` | `#1` | `4.1.2` Despesa com aluguel | `1.1.2` Bancos conta movimento | R$ 2.500,00 | 3 | ~3m19s (198,7 s) | `concluido` |

*\*Tempo de loop medido entre os eventos `[PLANNING]` e `[FINISH]` nos logs reais.*

### Validação determinística (`src/accounting_agent/tools/validator.py`)

Toda validação contábil é **100% código Python determinístico** com aritmética exata `Decimal`, verificando 6 regras:
1. Existência de pelo menos uma partida de `"debito"` e uma de `"credito"`.
2. Existência de todos os códigos de conta no `PlanoDeContasRepo` (`plano_repo.obter(codigo)`).
3. Todos os valores finitos, estritamente positivos (`> 0`) e com no máximo **2 casas decimais** (`exponent >= -2`, rejeitando ex.: `2500.005` sem arredondamento silencioso).
4. Igualdade exata `sum(debitos) == sum(creditos)` em `Decimal`.
5. Ausência de débito e crédito simultâneos na mesma conta.
6. `historico` e `justificativa` com pelo menos 5 caracteres úteis após `strip()`.

---

## 6. Evidências de execução

### 6.1 Auditoria determinística dos 7 logs reais

Todos os logs completos estão arquivados em [docs/logs/](./logs/). Resumo da verificação:
- **(a) Plano explícito antes das tools:** comprovado em 7/7 logs (`[PLANNING]` precede `[LOOP] Iniciando iteração 1/8`).
- **(b) Function calling sem plano no prompt:** comprovado em 7/7 logs — ambos os modelos chamaram `consultar_plano_de_contas` com `args={}` na iteração 1 para obter as 7 contas do catálogo.
- **(c) Validação determinística `D == C`:** comprovada em 7/7 logs pelo evento `[VALIDATION] Gate final aprovado`.
- **(d) Recuperação de falha transitória:** comprovada em `docs/logs/google/evidencia_retry_transitorio.log` (`Retry 1/3`, backoff `0.20s`, recuperação em `201 ms` sem desperdiçar iteração do LLM).
- **(e) Gabarito exato:** 100% de acerto nos Casos A, B e C em ambos os provedores.
- **Testes automatizados offline:** `.venv\Scripts\pytest -v` → **55 passed** em `tests/test_validator.py`, `tests/test_tools.py` e `tests/test_agent_loop.py`.

### 6.2 Execução completa — Caso A (Google AI Studio / `gemini-helium`)

Fonte: [`docs/logs/google/operacao_a.log`](./logs/google/operacao_a.log)

```text
Provedor: google
Modelo: gemini-helium
Thinking Level: minimal
Operação: Pagamento do aluguel do escritório referente a novembro de 2026, no valor de R$ 2.500,00, por transferência bancária.
Status: concluido
Motivo de parada: lancamento_registrado_e_validado
Iterações: 3

--- PLANO DE EXECUÇÃO (status inicial -> final) ---
Objetivo resumido: Registrar o pagamento do aluguel do escritório referente a novembro de 2026 via transferência bancária.
1. [pendente -> concluida] Consultar o plano de contas completo para identificar as contas contábeis corretas de despesa com aluguel e de conta bancária. (ferramenta: consultar_plano_de_contas)
2. [pendente -> concluida] Registrar o lançamento contábil em partidas dobradas no valor de R$ 2.500,00 referente ao pagamento do aluguel do escritório de novembro de 2026. (ferramenta: registrar_lancamento)
3. [pendente -> concluida] Apresentar confirmação final do registro realizado com a devida justificativa. (ferramenta: nenhuma (resposta final))

--- TRILHA CRONOLÓGICA DE EVENTOS ---
[2026-12-28T23:17:33.284] [PLANNING] Plano gerado:
Objetivo: Registrar o pagamento do aluguel do escritório referente a novembro de 2026 via transferência bancária.
1. [pendente] Consultar o plano de contas completo para identificar as contas contábeis corretas de despesa com aluguel e de conta bancária. (ferramenta: consultar_plano_de_contas)
2. [pendente] Registrar o lançamento contábil em partidas dobradas no valor de R$ 2.500,00 referente ao pagamento do aluguel do escritório de novembro de 2026. (ferramenta: registrar_lancamento)
3. [pendente] Apresentar confirmação final do registro realizado com a devida justificativa. (ferramenta: nenhuma (resposta final))
[2026-12-28T23:17:33.287] [LOOP] Iniciando iteração 1/8.
[2026-12-28T23:17:45.978] [TOOL] Ferramenta 'consultar_plano_de_contas' | args={} | status=success | retorno=1.1.1 | Caixa | Ativo
1.1.2 | Bancos conta movimento | Ativo
1.1.3 | Clientes (duplicatas a receber) | Ativo
2.1.1 | Fornecedores | Passivo
3.1.1 | Receita de serviços | Receita
4.1.1 | Despesa com material de escritório | Despesa
4.1.2 | Despesa com aluguel | Despesa
[2026-12-28T23:17:45.979] [LOOP] Iniciando iteração 2/8.
[2026-12-28T23:19:41.055] [TOOL] Ferramenta 'registrar_lancamento' | args={"credito": "1.1.2", "debito": "4.1.2", "historico": "Pagamento do aluguel do escritório referente a novembro de 2026 por transferência bancária.", "justificativa": "Débito em Despesa com aluguel (4.1.2) pelo reconhecimento da despesa do período e crédito em Bancos conta movimento (1.1.2) pela saída de recursos via transferência bancária.", "valor_credito": 2500, "valor_debito": 2500} | status=success | retorno=Lançamento #1 registrado com sucesso.
Débito: 4.1.2 (Despesa com aluguel) | R$ 2.500,00
Crédito: 1.1.2 (Bancos conta movimento) | R$ 2.500,00
Histórico: Pagamento do aluguel do escritório referente a novembro de 2026 por transferência bancária.
Justificativa: Débito em Despesa com aluguel (4.1.2) pelo reconhecimento da despesa do período e crédito em Bancos conta movimento (1.1.2) pela saída de recursos via transferência bancária.
[2026-12-28T23:19:41.055] [LOOP] Iniciando iteração 3/8.
[2026-12-28T23:20:38.314] [VALIDATION] Gate final aprovado: Lançamento #1 validado em partidas dobradas.
Débito: 4.1.2 (Despesa com aluguel) | R$ 2.500,00
Crédito: 1.1.2 (Bancos conta movimento) | R$ 2.500,00
Total débitos: R$ 2.500,00
Total créditos: R$ 2.500,00
Histórico: Pagamento do aluguel do escritório referente a novembro de 2026 por transferência bancária.
Justificativa: Débito em Despesa com aluguel (4.1.2) pelo reconhecimento da despesa do período e crédito em Bancos conta movimento (1.1.2) pela saída de recursos via transferência bancária.
[2026-12-28T23:20:38.314] [FINISH] Execução concluída com sucesso (motivo: lancamento_registrado_e_validado, iterações: 3).
```

### 6.3 Comparativo — LM Studio local (`google/gemma-4-12b-qat`)

Fontes: [`docs/logs/lmstudio/operacao_a.log`](./logs/lmstudio/operacao_a.log), [`operacao_b.log`](./logs/lmstudio/operacao_b.log) e [`operacao_c.log`](./logs/lmstudio/operacao_c.log)

Trecho fiel do Caso A no modelo local (`~20,8 s` no loop completo):

```text
Provedor: lmstudio
Modelo: google/gemma-4-12b-qat
Operação: Pagamento do aluguel do escritório referente a novembro de 2026, no valor de R$ 2.500,00, por transferência bancária.
Status: concluido
Motivo de parada: lancamento_registrado_e_validado
Iterações: 3

[2026-12-28T23:14:25.105] [PLANNING] Plano gerado:
Objetivo: Registrar o pagamento do aluguel do escritório de novembro de 2026.
1. [pendente] Consultar o plano de contas via `consultar_plano_de_contas` para identificar as contas de despesa de aluguel e a conta bancária utilizada. (ferramenta: consultar_plano_de_contas)
2. [pendente] Registrar o lançamento via `registrar_lancamento` debitando a conta de despesa de aluguel e creditando a conta bancária no valor de R$ 2.500,00. (ferramenta: registrar_lancamento)
3. [pendente] Apresentar confirmação final com justificativa. (ferramenta: nenhuma (resposta final))
[2026-12-28T23:14:25.108] [LOOP] Iniciando iteração 1/8.
[2026-12-28T23:14:30.595] [TOOL] Ferramenta 'consultar_plano_de_contas' | args={} | status=success | retorno=1.1.1 | Caixa | Ativo
...
[2026-12-28T23:14:40.437] [TOOL] Ferramenta 'registrar_lancamento' | args={"credito": "1.1.2", "debito": "4.1.2", "historico": "Pagamento do aluguel do escritório referente a novembro de 2026.", "justificativa": "Registro de despesa operacional de aluguel (débito) e redução do saldo em conta bancária (crédito).", "valor_credito": 2500, "valor_debito": 2500} | status=success | retorno=Lançamento #1 registrado com sucesso.
[2026-12-28T23:14:45.890] [VALIDATION] Gate final aprovado: Lançamento #1 validado em partidas dobradas.
[2026-12-28T23:14:45.891] [FINISH] Execução concluída com sucesso (motivo: lancamento_registrado_e_validado, iterações: 3).
```

Comparação qualitativa observada:
- O modelo local **`google/gemma-4-12b-qat`** foi **5× a 9× mais rápido** e previsível (13,9 s a 21,6 s por loop), mantendo 100% de precisão nos 3 casos.
- O modelo **`gemini-helium`** entregou justificativas mais detalhadas (por exemplo, classificando explicitamente a permutação entre contas do Ativo no Caso C), porém apresentou latências pontuais elevadas na API (115 s na iteração 2 do Caso A, 135 s na iteração 1 do Caso C e ~4m33s entre o fim do Caso A e o `[PLANNING]` do Caso B, compatível com fila ou *rate limit* / retries transitórios do provedor).

### 6.4 Resumo dos Casos B e C (Google AI Studio / `gemini-helium`)

- **Caso B** ([`docs/logs/google/operacao_b.log`](./logs/google/operacao_b.log)):
  - `args={"credito": "1.1.1", "debito": "4.1.1", "historico": "Compra de material de escritório à vista, paga em dinheiro.", "valor_credito": 480, "valor_debito": 480}`
  - `[VALIDATION] Gate final aprovado: Lançamento #2 validado em partidas dobradas.` (`Total débitos: R$ 480,00` | `Total créditos: R$ 480,00`)
- **Caso C** ([`docs/logs/google/operacao_c.log`](./logs/google/operacao_c.log)):
  - `args={"credito": "1.1.3", "debito": "1.1.2", "historico": "Recebimento de duplicata de cliente depositado em conta bancária.", "valor_credito": 1200, "valor_debito": 1200}`
  - `[VALIDATION] Gate final aprovado: Lançamento #3 validado em partidas dobradas.` (`Total débitos: R$ 1.200,00` | `Total créditos: R$ 1.200,00`)

### 6.5 Evidência explícita de resiliência / retry com backoff

Fonte: [`docs/logs/google/evidencia_retry_transitorio.log`](./logs/google/evidencia_retry_transitorio.log)

Executado com `--simular-erro-transitorio` (`falhas_transitorias_simuladas=1`), provando recuperação automática em `201 ms` dentro da própria iteração 1:

```text
[2026-12-28T23:33:43.938] [PLANNING] Plano gerado:
Objetivo: Registrar o pagamento do aluguel do escritório referente a novembro de 2026 no valor de R$ 2.500,00 via transferência bancária.
1. [pendente] Consultar o plano de contas completo para identificar as contas contábeis adequadas de despesa com aluguel e de disponibilidades bancárias. (ferramenta: consultar_plano_de_contas)
2. [pendente] Registrar o lançamento contábil balanceado em partidas dobradas referente ao pagamento do aluguel no valor de R$ 2.500,00. (ferramenta: registrar_lancamento)
3. [pendente] Apresentar confirmação final do registro realizado acompanhada da justificativa contábil. (ferramenta: nenhuma (resposta final))
[2026-12-28T23:33:43.942] [LOOP] Iniciando iteração 1/8.
[2026-12-28T23:35:48.623] [TOOL] Retry 1/3 na ferramenta 'consultar_plano_de_contas' após erro transitório (Serviço do plano de contas temporariamente indisponível (falha transitória simulada)). Aguardando 0.20s antes de nova tentativa.
[2026-12-28T23:35:48.824] [TOOL] Ferramenta 'consultar_plano_de_contas' | args={} | status=success | retorno=1.1.1 | Caixa | Ativo
1.1.2 | Bancos conta movimento | Ativo
1.1.3 | Clientes (duplicatas a receber) | Ativo
2.1.1 | Fornecedores | Passivo
3.1.1 | Receita de serviços | Receita
4.1.1 | Despesa com material de escritório | Despesa
4.1.2 | Despesa com aluguel | Despesa
[2026-12-28T23:35:48.824] [LOOP] Iniciando iteração 2/8.
[2026-12-28T23:36:49.813] [TOOL] Ferramenta 'registrar_lancamento' | args={"credito": "1.1.2", "debito": "4.1.2", "historico": "Pagamento do aluguel do escritório referente a novembro de 2026, por transferência bancária.", "justificativa": "Debita-se 4.1.2 (Despesa com aluguel) para reconhecer a despesa do período e credita-se 1.1.2 (Bancos conta movimento) pela saída de recursos da conta bancária via transferência.", "valor_credito": 2500, "valor_debito": 2500} | status=success | retorno=Lançamento #1 registrado com sucesso.
...
[2026-12-28T23:37:02.656] [VALIDATION] Gate final aprovado: Lançamento #1 validado em partidas dobradas.
[2026-12-28T23:37:02.656] [FINISH] Execução concluída com sucesso (motivo: lancamento_registrado_e_validado, iterações: 3).
```

---

## 7. O que resolvi e o que não resolvi

### O que foi resolvido (100% operacional)
- Todos os **8 requisitos obrigatórios** da Seção 3 do desafio: entrada em texto livre, plano explícito estruturado registrado em log antes das tools, duas ferramentas via *function calling* sem plano de contas nos prompts, *agent loop* com limites e critério determinístico de encerramento, tratamento de falhas (incluindo retry com backoff e `REPLAN`), partidas dobradas com justificativa, validação determinística em `Decimal` e execução real em LangChain.
- **Generalização multi-provedor comprovada:** Casos A, B e C corretos em 3 iterações tanto no **Google AI Studio (`gemini-helium`)** quanto no **LM Studio local (`google/gemma-4-12b-qat`)**.
- **Suíte offline completa (`pytest`):** 55 testes cobrindo inclusive cenários que não ocorreram espontaneamente nos logs felizes (autocorreção após conta inexistente, `invalid_tool_calls`, bloqueio de encerramento prematuro com `AIMessage` vazia, isolamento no mesmo ledger, `sem_progresso` independente da ordem das chaves, `erros_repetidos` e `limite_de_iteracoes`).

### Limitações conscientes e trade-offs (o que não foi resolvido na v0.4)
- **Interface 1D / 1C na ferramenta `registrar_lancamento`:** embora o modelo de domínio `LancamentoContabil` e o validador `validar_lancamento` já aceitem **lançamentos compostos (N débitos e M créditos)** (coberto por teste unitário), a ferramenta exposta ao LLM recebe intencionalmente um único débito e um único crédito para simplificar o JSON Schema e maximizar compatibilidade com modelos locais 12B.
- **Persistência apenas em memória:** `InMemoryPlanoDeContasRepo` e `InMemoryLedger` não persistem lançamentos entre execuções CLI (mas já estão desacoplados via `typing.Protocol`).
- **Observabilidade de retries do LLM:** os retries de ferramenta (`on_retry`) aparecem explicitamente no log `[TOOL]`, enquanto eventuais retries internos de `invoke_with_retry` em chamadas ao LLM (ex.: HTTP 429/5xx) não emitem evento `[LOOP]` intermediário — o que explica intervalos maiores entre chamadas na API do Google sem registro detalhado da causa no log.
- **Valor padrão de `LMSTUDIO_MODEL`:** o default em `config.py`/`.env.example` é `gemma-4-12b-it-qat`, enquanto o identificador efetivamente exposto pelo servidor LM Studio neste ambiente foi `google/gemma-4-12b-qat` (configurado no `.env` e documentado no `README.md`).
- **Sem aprovação humana (HITL) nem controle por alçada:** lançamentos válidos são registrados automaticamente no ledger em memória.
- **Operações compostas, tributos ou competência avançada:** não há tratamento de retenções fiscais, juros, parcelas ou apropriação de despesas antecipadas.

### O que faria diferente / próximos passos (v0.5+)
1. Adicionar **callback `on_retry` em `invoke_with_retry`** e cronometragem explícita da fase `PLANNING` para diagnosticar latências e *rate limits* de API diretamente nos logs.
2. Evoluir `registrar_lancamento` para aceitar **listas de partidas (`N:M`)**, aproveitando o suporte já pronto em `LancamentoContabil` e `validar_lancamento`.
3. Implementar adaptadores concretos de **`PlanoDeContasRepo` e `LedgerRepo` em SQLite/PostgreSQL**, além de *skills* especializadas no pacote reservado `src/accounting_agent/skills/`.
4. Incorporar **aprovação humana (*human-in-the-loop*) por alçada** antes da efetivação de lançamentos acima de um limite monetário.
5. Adicionar exceção explícita `!docs/logs/**/*.log` no `.gitignore` (na v0.4 os logs foram versionados explicitamente para preservar o `.gitignore` padrão Python).

---

### Evolução pós-v0.4 (patch v0.4.1 — Grounding determinístico de valor)

Após a entrega da tag base `v0.4` (`15ad9f2`), o patch **`v0.4.1` (`hotfix/amount-grounding`)** fechou uma brecha entre **consistência interna** (`total_debitos == total_creditos`) e **fidelidade ao valor de entrada**: um LLM podia propor um lançamento balanceado com valor errado (ex.: `R$ 250,00` / `R$ 250,00` para uma operação de `R$ 2.500,00`) e passar pela validação puramente interna.

**O que mudou (100% determinístico e sem expor o texto ao LLM):**
- **`extrair_valores_brl(texto)` e `avaliar_grounding_valores(operacao_texto)`** em `src/accounting_agent/tools/validator.py`: extraem valores explícitos `R$` em `Decimal` exato (sem `float` e sem arredondamento silencioso), respeitando pontuação adjacente (ex.: `R$ 2.500,00,`) e ignorando formatos ambíguos (ex.: `R$ 2500.50`, `R$ 2.500,00,5`).
- **`validar_lancamento(..., operacao_texto=None)`** (retrocompatível):
  - **1 único valor `R$` explícito:** exige `total_debitos == valor_esperado` e `total_creditos == valor_esperado` em `Decimal`; em caso de divergência, retorna erro claro indicando o valor original vs. valores propostos (acionando `REPLAN` no loop).
  - **0 valores ou `> 1` valores `R$`:** **não bloqueia** (evita falsos bloqueios em operações sem `R$`, valores por extenso ou frases com principal + encargos) e emite evento observável `[VALIDATION]` informando que a validação cruzada automática foi ignorada.
- **Injeção fora do schema do LLM:** `operacao_texto` **não** foi adicionado a `RegistrarLancamentoArgs`; o `AccountingAgent.executar(operacao)` injeta o texto original diretamente em `build_accounting_tools(...)` e no gate final `_obter_lancamento_novo_valido(...)` (dupla garantia).
- **Versão atualizada** para `0.4.1` em `pyproject.toml` e no rótulo do CLI em `src/accounting_agent/__main__.py`.

**Verificação e evidências da `v0.4.1`:**
- **Suíte offline (`pytest -v`):** ampliada de 55 para **79 testes passando** (cobrindo extração BRL, formatos ambíguos, valor único válido/divergente, não bloqueio para `None`/0/`> 1`, ocultação de `operacao_texto` no schema da tool, autocorreção com `REPLAN`, aviso em múltiplos valores e interrupção por `erros_repetidos` de grounding).
- **Novos logs reais** preservados separadamente em [`docs/logs/v0.4.1/`](./logs/v0.4.1/) (sem sobrescrever `docs/logs/google/` e `docs/logs/lmstudio/` da `v0.4`):
  - **LM Studio (`google/gemma-4-12b-qat`)** — 3/3 corretos em 3 iterações, sem regressões: [`operacao_a.log`](./logs/v0.4.1/lmstudio/operacao_a.log) (20,9 s), [`operacao_b.log`](./logs/v0.4.1/lmstudio/operacao_b.log) (13,9 s) e [`operacao_c.log`](./logs/v0.4.1/lmstudio/operacao_c.log) (20,9 s).
  - **Google AI Studio (`gemini-helium`)** — [`operacao_a.log`](./logs/v0.4.1/google/operacao_a.log): D `4.1.2` / C `1.1.2`, R$ 2.500,00 em 3 iterações (2m46,8 s, compatível com a latência observada na `v0.4`).
  - **Aviso não bloqueante para múltiplos `R$`** — [`aviso_multiplos_valores.log`](./logs/v0.4.1/lmstudio/aviso_multiplos_valores.log) (`R$ 2.500,00` + `R$ 50,00`): emitiu `[VALIDATION] aviso: múltiplos valores 'R$' encontrados na operação (R$ 2.500,00, R$ 50,00); validação cruzada automática ignorada para evitar falso bloqueio.` e concluiu com D `4.1.2` / C `1.1.2` de R$ 2.550,00 em 3 iterações (22,3 s).
  - *(Nota: os logs em `docs/logs/v0.4.1/` foram capturados imediatamente antes do ajuste cosmético do cabeçalho `0.4` → `0.4.1` em `__main__.py`.)*

**Limitação remanescente e achado para `v0.5+`:**
- Valores por extenso e operações com múltiplos valores monetários continuam sem validação cruzada automática e dependem de entrada estruturada, interface de partidas compostas (`N:M`) ou revisão humana (HITL) na `v0.5+`.
- No teste real [`aviso_multiplos_valores.log`](./logs/v0.4.1/lmstudio/aviso_multiplos_valores.log), o modelo planejou corretamente um lançamento composto (*Despesa de Aluguel* R$ 2.500,00 + *Despesa de Multas/Penalidades* R$ 50,00), mas — por não existir conta de multas no plano de 7 contas nem suporte a múltiplos débitos na ferramenta `registrar_lancamento` — consolidou os R$ 50,00 em `4.1.2` e deixou texto em tom de rascunho na `justificativa`, reforçando a importância de plano expandido, partidas compostas e escalonamento para HITL na próxima evolução.
