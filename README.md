# AccountingAgent 0.4

> **Patch `v0.4.1` (`hotfix/amount-grounding`):** adiciona *guardrail* determinístico de *grounding* monetário BRL (`R$`) em `Decimal`, cruzando o valor único explícito da operação original com os totais propostos em `registrar_lancamento` e no gate final (sem expor o texto ao LLM e sem bloquear operações com 0 ou múltiplos `R$`, que emitem aviso `[VALIDATION]`).

Agente contábil CLI desenvolvido em Python + LangChain para o **Ciclo 1 (Planning e Execução)** do curso *Engenharia de Agentes em Produção* (I2A2 Brasil).

O agente recebe uma operação contábil em texto livre, gera explicitamente um plano estruturado antes de agir, executa esse plano via *function calling* em um *agent loop* resiliente e entrega um lançamento contábil em **partidas dobradas** validado por **código determinístico** (`Decimal`).

- Suporte nativo a dois provedores via padrão **Strategy** (`LLMProviderStrategy`):
  - **Google Gemini Developer API (Google AI Studio)** — padrão `gemini-helium` (`thinking_level=minimal`).
  - **LM Studio local (OpenAI-compatible)** — validado com **`google/gemma-4-12b-qat`** (`streaming=False`, `method="json_schema"` e higienização de tags de raciocínio).
- O plano de contas **nunca** é copiado em prompts: ele é consultado exclusivamente por meio da ferramenta `consultar_plano_de_contas`.

---

## Arquitetura

```mermaid
flowchart TD
    U["Operação em texto livre (&lt;operacao&gt;)"] --> P["Fase 1: Planner\nPlanoGerado -> PlanoExecucao"]
    P --> L["Fase 2: Agent Loop\n(max_iterations=8, max_consecutive_errors=3)"]
    L -->|"function calling"| E["Executor Seguro\npré-validação Pydantic + retry backoff"]
    E --> T1["consultar_plano_de_contas\n(PlanoDeContasRepo)"]
    E --> T2["registrar_lancamento\n(validar_lancamento + LedgerRepo)"]
    T1 --> L
    T2 --> L
    L -->|"sem tool_calls"| G{"Gate Determinístico\nlançamento novo válido?"}
    G -->|"não"| L
    G -->|"sim"| F["Resposta Final + Log Estruturado"]
```

Principais decisões de engenharia:
- **Separação DTO × Estado:** `PlanoGerado` (schema enxuto do LLM) é convertido por `PlanoExecucao.from_gerado()` renumerando etapas `1..N` e forçando `status="pendente"`.
- **Resiliência a falhas:** fallback JSON puro no planner (`extract_text` + `extract_json_object`), pré-validação Pydantic explícita no executor, backoff exponencial em `ErroTransitorio` e `invoke_with_retry` para HTTP 429/5xx/timeouts.
- **Proteções do loop:** gate determinístico de encerramento isolado por execução, proteção anti-`AIMessage` vazia (evita HTTP 400 na API do Gemini), detecção canônica de `sem_progresso` (independe da ordem das chaves em `args`), tratamento de `invalid_tool_calls`, `erros_repetidos` e `limite_de_iteracoes`.
- **Inversão de dependência:** `PlanoDeContasRepo` e `LedgerRepo` via `typing.Protocol` (implementações em memória prontas para troca por SQLite/ERP).
- **Observabilidade:** eventos cronológicos (`PLANNING`, `LOOP`, `TOOL`, `REPLAN`, `VALIDATION`, `ERROR`, `FINISH`) sem truncamento de argumentos ou retornos.

---

## Estrutura do Repositório

```text
Projeto_AccountingAgent_I2A2Challenge/
├── pyproject.toml
├── README.md
├── .env.example
├── .gitignore
├── LICENSE
├── src/
│   └── accounting_agent/
│       ├── __init__.py
│       ├── __main__.py               # CLI (python -m accounting_agent)
│       ├── config.py                 # Settings imutável e load_settings()
│       ├── llm/
│       │   ├── __init__.py
│       │   └── factory.py            # Strategy multi-provedor, extract_text, retry
│       ├── tools/
│       │   ├── __init__.py
│       │   ├── chart_of_accounts.py  # Plano oficial (7 contas) e Protocols
│       │   ├── validator.py          # Validador determinístico (Decimal)
│       │   ├── accounting_tools.py   # Ferramentas LangChain
│       │   └── executor.py           # Execução segura com retry e callback
│       ├── agents/
│       │   ├── __init__.py
│       │   ├── schemas.py            # DTOs e modelos de estado/resultado
│       │   ├── prompts.py            # Prompts enxutos sem plano de contas
│       │   ├── planner.py            # Structured output + fallback JSON
│       │   └── accounting_agent.py   # Agent loop e gate final
│       └── skills/
│           └── __init__.py           # Ponto de extensão reservado (v0.5+)
├── tests/
│   ├── test_validator.py
│   ├── test_tools.py
│   └── test_agent_loop.py
└── docs/
    ├── SPEC_v0.4.md
    ├── relatorio_v0.4.md
    └── logs/
        ├── google/
        │   ├── operacao_a.log
        │   ├── operacao_b.log
        │   ├── operacao_c.log
        │   └── evidencia_retry_transitorio.log
        ├── lmstudio/
        │   ├── operacao_a.log
        │   ├── operacao_b.log
        │   └── operacao_c.log
        └── v0.4.1/
            ├── google/
            │   └── operacao_a.log
            └── lmstudio/
                ├── operacao_a.log
                ├── operacao_b.log
                ├── operacao_c.log
                └── aviso_multiplos_valores.log
```

---

## Pré-requisitos e Instalação

- **Python >= 3.11**
- Pelo menos um provedor configurado:
  - Chave da **Google Gemini Developer API** (Google AI Studio), **ou**
  - **LM Studio** local com modelo que suporte *tools* (recomendado: **`google/gemma-4-12b-qat`**, contexto `>= 8192`).

### Opção 1 — `uv`

```powershell
uv venv
uv pip install -e ".[dev]"
```

### Opção 2 — `venv` + `pip`

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

*(No Linux/macOS, ative com `source .venv/bin/activate`.)*

---

## Configuração (`.env`)

Copie `.env.example` para `.env` e preencha apenas o necessário. O arquivo `.env` está no `.gitignore` — **nenhuma chave de API deve ser versionada**.

```powershell
Copy-Item .env.example .env
```

Principais variáveis:

```sh
# Provedor ativo: "google" ou "lmstudio"
LLM_PROVIDER=google

# Google Gemini Developer API (Google AI Studio)
GOOGLE_API_KEY=sua_chave_aqui
GOOGLE_MODEL=gemini-helium
GOOGLE_THINKING_LEVEL=minimal

# LM Studio local (OpenAI-compatible)
LMSTUDIO_BASE_URL=http://localhost:1234/v1
LMSTUDIO_API_KEY=lm-studio
LMSTUDIO_MODEL=google/gemma-4-12b-qat

# Parâmetros e limites do loop
LLM_TEMPERATURE=
LLM_MAX_RETRIES=3
LLM_RETRY_BASE_DELAY=1.0
MAX_ITERATIONS=8
MAX_CONSECUTIVE_ERRORS=3
TOOL_MAX_RETRIES=3
TOOL_RETRY_BASE_DELAY=0.2
```

> **Dica (LM Studio):** o identificador carregado no servidor do LM Studio pode incluir prefixo de organização (neste ambiente: `google/gemma-4-12b-qat`), enquanto o valor inicial em `.env.example` usa `gemma-4-12b-it-qat`. Ajuste `LMSTUDIO_MODEL` para o identificador exato exibido no LM Studio (ou `lms ls`). No Windows, caso `localhost` resolva IPv6 com atraso, prefira `http://127.0.0.1:1234/v1`.

---

## Como Executar

### 1. Testes offline (sem chamadas de API)

```powershell
.\.venv\Scripts\pytest -v
```

Suíte atual: **85 testes unitários e de integração offline** cobrindo validador contábil (incluindo *grounding* monetário BRL), ferramentas, executor seguro, sanitização multi-modelo, planner, fallback JSON, *fail-fast* em cota HTTP 429, loop resiliente e CLI.

### 2. Google AI Studio (`--provider google`)

```powershell
# Caso A (obrigatório)
.\.venv\Scripts\python -m accounting_agent --provider google --caso A

# Todos os casos oficiais (A, B e C) salvando logs individuais em UTF-8
.\.venv\Scripts\python -m accounting_agent --provider google --caso todos --salvar-logs-dir docs/logs/google/
```

### 3. LM Studio local (`--provider lmstudio`)

Inicie o *Local Server* no LM Studio (`http://localhost:1234/v1`) com suporte a *Tools* ativo e execute:

```powershell
.\.venv\Scripts\python -m accounting_agent --provider lmstudio --caso todos --salvar-logs-dir docs/logs/lmstudio/
```

### 4. Casos individuais e texto livre

```powershell
# Casos B ou C
.\.venv\Scripts\python -m accounting_agent --provider lmstudio --caso B
.\.venv\Scripts\python -m accounting_agent --provider lmstudio --caso C

# Operação arbitrária em texto livre
.\.venv\Scripts\python -m accounting_agent --provider google --operacao "Pagamento de fornecedor no valor de R$ 950,00 por transferência bancária."

# Salvando em diretório padrão (docs/logs/) ou customizado (funciona também para caso único)
.\.venv\Scripts\python -m accounting_agent --provider google --caso A --salvar-logs-dir
.\.venv\Scripts\python -m accounting_agent --provider google --caso todos --salvar-log docs/logs/execucao_completa.log
```

### 5. Simulação de falha transitória (retry com backoff)

Injeta 1 `ErroTransitorio` simulado na primeira chamada a `consultar_plano_de_contas` para demonstrar recuperação automática e registro no log:

```powershell
.\.venv\Scripts\python -m accounting_agent --provider google --caso A --simular-erro-transitorio --salvar-log docs/logs/google/evidencia_retry_transitorio.log
```

> **Cota esgotada (`HTTP 429 / RESOURCE_EXHAUSTED`):** erros de cota/rate limit **não** disparam retries (nem no SDK do Gemini nem no *fallback* JSON do planner). A execução é encerrada imediatamente com `motivo_parada="cota_esgotada"`, exibindo no terminal e gravando no log o modelo, o limite informado, o prazo estimado de renovação (quando enviado pela API) e o link [aistudio.google.com/rate-limit](https://aistudio.google.com/rate-limit). Em `--caso todos`, os casos restantes também são abortados.

---

## Documentação e Evidências

- **Relatório oficial da entrega:** [docs/relatorio_v0.4.md](docs/relatorio_v0.4.md)
- **Especificação técnica consolidada:** [docs/SPEC_v0.4.md](docs/SPEC_v0.4.md)
- **Roadmap, ideias futuras e usabilidade (`v0.5+`):** [docs/ROADMAP.md](docs/ROADMAP.md)
- **Logs reais de execução:** [docs/logs/google/](docs/logs/google/), [docs/logs/lmstudio/](docs/logs/lmstudio/) e [docs/logs/v0.4.1/](docs/logs/v0.4.1/)

---

## Licença

Distribuído sob a licença **MIT**. Consulte o arquivo [LICENSE](LICENSE).
