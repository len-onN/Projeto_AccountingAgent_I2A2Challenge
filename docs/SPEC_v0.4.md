# SPEC Técnica — AccountingAgent 0.4 (v2.1 Consolidada)

Ciclo 1: Planning e Execução · Curso Engenharia de Agentes em Produção (I2A2 Brasil)  
Status: Consolidada e pronta para execução em blocos com otimização de tokens

---

## 1. Objetivo e Escopo

Implementar o **AccountingAgent 0.4**: um agente contábil CLI em Python + LangChain que recebe uma operação contábil em texto livre, gera um plano explícito em lista ordenada antes de agir, executa esse plano via _function calling_ dentro de um _agent loop_ resiliente a falhas e entrega um lançamento contábil em partidas dobradas validado por código determinístico, suportando tanto a **Google Gemini Developer API (Google AI Studio)** quanto execução local via **LM Studio (`Gemma 4 12B QAT`)**.

### Fora de escopo (não implementar na v0.4)

- Interface web, API HTTP (FastAPI/Flask), frontend, chat interativo persistente ou RAG.
- Carregamento direto de arquivos `.gguf` via `llama-cpp-python`.
- Cópia ou colagem do plano de contas dentro de qualquer prompt do LLM (o plano deve ser consultado exclusivamente por meio de ferramenta).

---

## 2. Estrutura de Pastas (Padrão Oficial da Aula 1)

A própria pasta do repositório Git atual (`Projeto_AccountingAgent_I2A2Challenge/`) é a raiz do projeto — **não criar subpasta `accounting-agent/` aninhada**. Manter a árvore abaixo, com ambiente virtual isolado (`uv` ou `venv`), Git desde o primeiro commit e licença MIT:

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
│       ├── __main__.py
│       ├── config.py
│       ├── llm/
│       │   ├── __init__.py
│       │   └── factory.py
│       ├── tools/
│       │   ├── __init__.py
│       │   ├── chart_of_accounts.py
│       │   ├── validator.py
│       │   ├── accounting_tools.py
│       │   └── executor.py
│       ├── agents/
│       │   ├── __init__.py
│       │   ├── schemas.py
│       │   ├── prompts.py
│       │   ├── planner.py
│       │   └── accounting_agent.py
│       └── skills/
│           └── __init__.py
├── tests/
│   ├── test_validator.py
│   ├── test_tools.py
│   └── test_agent_loop.py
└── docs/
    ├── SPEC_v0.4.md
    ├── relatorio_v0.4.md
    └── logs/
```

- **`src/accounting_agent/skills/__init__.py`:** manter com docstring explícita indicando que o pacote é o ponto de extensão reservado para habilidades especializadas dos próximos ciclos do curso (`v0.5+`), preservando 100% de fidelidade à estrutura da Aula 1 sem código morto.
- **Higiene do repositório na entrega (`v0.4`):** no Bloco 3, copiar esta SPEC consolidada para `docs/SPEC_v0.4.md` e manter materiais de apoio das aulas (`exercicios/` e enunciado) organizados/documentados no `README.md` para que a raiz avaliada reflita claramente o padrão oficial.

---

## 3. Empacotamento, Dependências e Configuração

### `pyproject.toml` (layout `src/`)

- Declarar `[build-system]` (`hatchling` ou `setuptools`) configurando o pacote em `src/accounting_agent` para suportar instalação editável (`uv sync` ou `pip install -e .`) e execução via `python -m accounting_agent`.
- Declarar `[tool.pytest.ini_options]` com `pythonpath = ["src"]` para que `pytest` funcione diretamente sem `ModuleNotFoundError`.
- Dependências principais:
  - `python >= 3.11`
  - `langchain-core >= 0.3`
  - `langchain-google-genai >= 2.0` (provedor Google Gemini Developer API / AI Studio)
  - `langchain-openai >= 0.2` (provedor local LM Studio via endpoint OpenAI-compatible)
  - `pydantic >= 2.0`
  - `python-dotenv >= 1.0`
- Dependências de desenvolvimento:
  - `pytest >= 8.0`

### Variáveis de ambiente (`.env.example` — `.env` obrigatório no `.gitignore`)

```sh
# Provedor ativo: "google" ou "lmstudio"
LLM_PROVIDER=google

# Google Gemini Developer API / Google AI Studio (quando LLM_PROVIDER=google)
GOOGLE_API_KEY=sua_chave_aqui
GOOGLE_MODEL=gemini-helium
# Nivel de raciocinio do gemini-helium: minimal | low | medium | high | xhigh
GOOGLE_THINKING_LEVEL=minimal

# LM Studio local OpenAI-compatible (quando LLM_PROVIDER=lmstudio)
# Recomendado: Gemma 4 12B QAT (ex.: lmstudio-community/gemma-4-12b-it-qat ou gemma-4-12b-it-qat-q4_0)
LMSTUDIO_BASE_URL=http://localhost:1234/v1
LMSTUDIO_API_KEY=lm-studio
LMSTUDIO_MODEL=gemma-4-12b-it-qat

# Parametros do LLM e limites do agent loop
LLM_TEMPERATURE=
LLM_MAX_RETRIES=3
LLM_RETRY_BASE_DELAY=1.0
MAX_ITERATIONS=8
MAX_CONSECUTIVE_ERRORS=3
TOOL_MAX_RETRIES=3
TOOL_RETRY_BASE_DELAY=0.2
```

### `src/accounting_agent/config.py`

- Dataclass imutável `@dataclass(frozen=True) class Settings` + função fábrica `load_settings(provider_override: Optional[str] = None) -> Settings` que executa `load_dotenv()`.
- Permitir instanciar `Settings(...)` diretamente em testes unitários sem depender de mutação de `os.environ`.
- Validar `llm_provider` em `{"google", "lmstudio"}` (aplicando `provider_override` antes da validação, para que `--provider lmstudio` funcione mesmo sem `GOOGLE_API_KEY` preenchida no `.env`).
- Se `llm_provider == "google"` e `google_api_key` estiver ausente, vazia ou igual a `"sua_chave_aqui"`, lançar `ValueError` com mensagem clara de configuração.
- Carregar `google_model` (padrão `"gemini-helium"`) e `google_thinking_level` (opcional, padrão `"minimal"`; quando informado e não vazio, validar em `{"minimal", "low", "medium", "high", "xhigh"}`).
- Tratar `llm_temperature` como `Optional[float]` (`None` quando vazio ou ausente no `.env`).

---

## 4. Camada de LLM: Strategy/Adapter, Normalização e Resiliência (`src/accounting_agent/llm/factory.py`)

### 4.1 Padrão Strategy por Provedor (`LLMProviderStrategy`)

Isolar diferenças entre Google AI Studio e LM Studio em estratégias coesas (evitando `if provider == ...` espalhados pelo projeto):

- **`LLMProviderStrategy(Protocol)`** com métodos:
  - `create_chat_model(settings: Settings) -> BaseChatModel`
  - `bind_structured_output(llm: BaseChatModel, schema: type[BaseModel]) -> Runnable`
- **`GoogleGeminiStrategy`**:
  - `create_chat_model`: monta `kwargs` com `model=settings.google_model` e `api_key=settings.google_api_key`. Passa `thinking_level=settings.google_thinking_level` quando definido (padrão `"minimal"` para baixa latência e economia de tokens). Passa `temperature=settings.llm_temperature` somente quando `is not None`. Retorna `ChatGoogleGenerativeAI(**kwargs)`.
  - `bind_structured_output`: retorna `llm.with_structured_output(schema)`.
- **`LMStudioStrategy`**:
  - `create_chat_model`: usa `temperature = settings.llm_temperature if settings.llm_temperature is not None else 0.0` e **obrigatoriamente `streaming=False`** (evita falhas de parser no `langchain-openai` quando o Gemma 4 emite chunks internos de raciocínio). Retorna `ChatOpenAI(model=settings.lmstudio_model, base_url=settings.lmstudio_base_url, api_key=settings.lmstudio_api_key, temperature=temperature, streaming=False)`.
  - `bind_structured_output`: retorna `llm.with_structured_output(schema, method="json_schema")` quando `llm` aceitar o kwarg `method` (ou `llm.with_structured_output(schema)` para dublês de teste), garantindo compatibilidade tanto com a gramática GBNF do LM Studio quanto com `ModeloSimulado`.
- Helpers públicos do módulo:
  - `get_provider_strategy(settings: Settings) -> LLMProviderStrategy`
  - `create_chat_model(settings: Settings) -> BaseChatModel`
  - `build_structured_llm(llm: BaseChatModel, schema: type[BaseModel], settings: Settings) -> Runnable`

### 4.2 Normalização de Saída Multi-Modelo (`extract_text` e `extract_json_object`)

- **`extract_text(message: AIMessage) -> str`**:
  1. Se `message.content` for `list` (comum no `ChatGoogleGenerativeAI` com _thinking_), concatenar apenas itens `str` ou dicionários com `block.get("type") == "text"`, ignorando blocos `type == "thinking"` / raciocínio interno.
  2. Sobre a string resultante (seja originalmente `str` ou extraída da lista), remover via regex (`re.DOTALL | re.IGNORECASE`) eventuais blocos de raciocínio nativo vazados como texto bruto pelo **Gemma 4 no LM Studio**:
     - `<think>.*?</think>`
     - `<\|channel>thought.*?<channel\|>`
     - `<\|thought\|>.*?<\|/thought\|>`
  3. Retornar o texto com `.strip()`.
- **`extract_json_object(text: str) -> str`**:
  - Remove cercas Markdown (` ```json ... ``` ` ou ` ``` ... ``` `) e extrai a substring do primeiro `{` ao último `}` correspondente (ou levanta `ValueError` se não houver objeto JSON), blindando o fallback do `planner.py` contra preâmbulos/comentários de modelos locais.

### 4.3 Proteção contra Falhas Transitórias de LLM (`invoke_with_retry`)

- **`invoke_with_retry(callable_fn, max_retries: int, base_delay: float)`**:
  - Protege chamadas ao LLM contra erros transitórios (rate limit HTTP 429 no Free Tier, timeouts, `ConnectionError` e erros 5xx).
  - Aplica backoff exponencial (`base_delay * (2 ** tentativa)`) apenas para exceções transitórias; erros definitivos de configuração, schema ou autenticação (ex.: `ValueError`, `ValidationError`, HTTP 401/403) falham imediatamente sem desperdiçar tentativas.

---

## 5. Domínio Contábil, Contratos e Ferramentas (`src/accounting_agent/tools/`)

### 5.1 Plano de Contas Oficial e Contratos de Repositório (`chart_of_accounts.py`)

Usar **exatamente** os 7 códigos no padrão `X.X.X` do desafio (não reutilizar os códigos `X.X.XX` dos notebooks das Aulas 2 e 3):

| Código  | Conta                              | Grupo   |
| :------ | :--------------------------------- | :------ |
| `1.1.1` | Caixa                              | Ativo   |
| `1.1.2` | Bancos conta movimento             | Ativo   |
| `1.1.3` | Clientes (duplicatas a receber)    | Ativo   |
| `2.1.1` | Fornecedores                       | Passivo |
| `3.1.1` | Receita de serviços                | Receita |
| `4.1.1` | Despesa com material de escritório | Despesa |
| `4.1.2` | Despesa com aluguel                | Despesa |

- Dataclass imutável `ContaContabil(codigo: str, nome: str, grupo: str)`.
- Função pura `normalizar_texto(texto: str) -> str` (normalização Unicode `NFKD`, remoção de acentos, `lower()` e `strip()`).
- Contratos de escalabilidade via `typing.Protocol` (_Dependency Inversion_ + _Repository Pattern_, prontos para futura troca por SQLite/ERP sem tocar no agente):
  - `PlanoDeContasRepo(Protocol)`: `obter(codigo: str) -> Optional[ContaContabil]`, `listar() -> list[ContaContabil]` e `buscar(termo: str) -> list[ContaContabil]`. Implementação padrão: `InMemoryPlanoDeContasRepo`.
  - `LedgerRepo(Protocol)`: `registrar(partidas: list[Partida], historico: str, justificativa: str) -> LancamentoContabil`, `obter(lancamento_id: int) -> Optional[LancamentoContabil]`, `listar() -> list[LancamentoContabil]` e `contar() -> int`. Implementação padrão: `InMemoryLedger`.

### 5.2 Validador Determinístico (`validator.py`)

Princípio central do curso: validação contábil é **100% código determinístico**, nunca delegada ao LLM.

- Modelos Pydantic:
  - `Partida(conta: str, tipo: Literal["debito", "credito"], valor: Decimal)`
  - `LancamentoContabil(id: int, partidas: list[Partida], historico: str, justificativa: str)`
    - Propriedades derivadas: `debitos -> list[Partida]`, `creditos -> list[Partida]`, `total_debitos -> Decimal`, `total_creditos -> Decimal` e `eh_simples -> bool`.
    - Preparado para lançamentos compostos (N débitos e M créditos).
- Função pura `validar_lancamento(partidas: list[Partida], historico: str, justificativa: str, plano_repo: PlanoDeContasRepo) -> list[str]`:
  Retorna lista de erros (vazia se válido), verificando:
  1. Há pelo menos uma partida de `"debito"` e uma de `"credito"`.
  2. Todos os códigos de conta existem via `plano_repo.obter(codigo)`.
  3. Todas as partidas possuem `valor > 0` e no máximo 2 casas decimais (`valor.as_tuple().exponent >= -2`, rejeitando `2500.005` sem arredondamento silencioso).
  4. `sum(debitos) == sum(creditos)` com aritmética exata `Decimal`.
  5. Não há débito e crédito simultâneos na mesma conta.
  6. `historico` e `justificativa` possuem ao menos 5 caracteres após `strip()`.

### 5.3 Exceções e Ferramentas (`accounting_tools.py`)

- Exceções de domínio:
  - `ErroFerramenta(Exception)`: falha previsível e corrigível pelo agente (conta inexistente, partidas desbalanceadas, >2 casas decimais, busca sem resultado).
  - `ErroTransitorio(Exception)`: falha temporária (rede, timeout, indisponibilidade) sujeita a retry com backoff.
- Factory `build_accounting_tools(ledger: LedgerRepo, plano_repo: PlanoDeContasRepo, falhas_transitorias_simuladas: int = 0) -> list[BaseTool]`:
  - Configurar explicitamente todas as ferramentas com `handle_tool_error=False` e `handle_validation_error=False`.
  - Quando `falhas_transitorias_simuladas > 0` (padrão `0`; ativado apenas sob demanda via CLI `--simular-erro-transitorio` ou testes), as primeiras `N` chamadas a `consultar_plano_de_contas` decrementam o contador interno e levantam `ErroTransitorio("Serviço do plano de contas temporariamente indisponível (falha transitória simulada)")`, permitindo demonstrar recuperação real nos logs de evidência.
  - **Ferramenta 1 — `consultar_plano_de_contas`**:
    - Schema `ConsultarPlanoArgs`: `termo: Optional[str] = Field(default=None, description="Opcional. Parte do nome, código ou grupo da conta (ex.: 'aluguel', 'banco'). Omita ou envie vazio para listar todas as contas do plano de uma só vez (recomendado).")`
    - Comportamento: se `termo` for `None`, vazio, `"todos"` ou `"*"`, lista todas as 7 contas formatadas (`codigo | nome | grupo`). Caso contrário, filtra via `plano_repo.buscar(termo)` por substring normalizada em código, nome ou grupo. Se nada for encontrado, lança `ErroFerramenta` orientando a tentar um termo mais curto ou chamar sem `termo` para listar o plano completo.
  - **Ferramenta 2 — `registrar_lancamento`**:
    - Schema `RegistrarLancamentoArgs`:
      - `debito: str` (`pattern=r"^\d\.\d\.\d$"`, código da conta debitada)
      - `credito: str` (`pattern=r"^\d\.\d\.\d$"`, código da conta creditada)
      - `valor_debito: float` (`gt=0`, valor debitado em reais)
      - `valor_credito: float` (`gt=0`, valor creditado em reais)
      - `historico: str` (`min_length=5`, descrição objetiva do fato contábil)
      - `justificativa: str` (`min_length=5`, justificativa curta da escolha das contas de débito e crédito)
    - Nota arquitetural: manter `float` separado em `valor_debito` e `valor_credito` produz JSON Schema simples (sem `anyOf` de `Decimal`, maximizando compatibilidade com Gemini e Gemma 4 12B no LM Studio) e exercita de ponta a ponta a validação determinística de partidas dobradas (`sum(debitos) == sum(creditos)`).
    - Comportamento: converte com `Decimal(str(valor_debito))` e `Decimal(str(valor_credito))`, monta as duas `Partida` e chama `validar_lancamento(...)`. Se houver erros, lança `ErroFerramenta` listando todas as violações e como corrigir. Se válido, registra no `ledger` e retorna resumo textual claro (ID, conta debitada + nome, conta creditada + nome, valor formatado, histórico e justificativa).

### 5.4 Executor Seguro (`executor.py`)

Função `executar_com_seguranca(call: dict, ferramentas: dict[str, BaseTool], max_tentativas: int = 3, espera_base: float = 0.2, on_retry: Optional[Callable[[int, int, Exception, float], None]] = None) -> ToolMessage`:

- Devolve **sempre** uma `ToolMessage` com `tool_call_id=call["id"]` e `name=call["name"]`, nunca deixando exceções derrubarem o loop:
  1. **Ferramenta inexistente:** `ToolMessage(content="ERRO: ...", status="error")` listando as ferramentas disponíveis.
  2. **Validação Pydantic explícita antes da execução:** se `tool.args_schema` existir, validar explicitamente `tool.args_schema.model_validate(call.get("args") or {})` antes de invocar a ferramenta — garantindo captura 100% determinística de `pydantic.ValidationError` independentemente da versão do `langchain-core`, devolvendo `status="error"` com resumo legível campo a campo.
  3. **`ErroFerramenta`:** captura e devolve `ToolMessage(content=f"ERRO: {e}", status="error")`.
  4. **`ErroTransitorio`:** repete até `max_tentativas` com backoff exponencial (`atraso = espera_base * (2 ** (tentativa - 1))`); antes do `time.sleep(atraso)`, chama `on_retry(tentativa, max_tentativas, e, atraso)` se fornecido (para registro observável no log do agente). Esgotadas as tentativas, devolve `status="error"` informando indisponibilidade após `max_tentativas` tentativas.
  5. **`Exception` inesperada:** captura sem vazar _stack trace_ e devolve `status="error"` seguro.

---

## 6. Planning, Agent Loop e Observabilidade (`src/accounting_agent/agents/`)

### 6.1 Schemas: Separação entre DTO de Planejamento e Estado de Execução (`schemas.py`)

Separar o schema enxuto enviado ao LLM do modelo de estado mutável do agente (economiza tokens de schema, impede o LLM de alucinar `status="concluida"` no planning e evita falhas de gramática JSON Schema com `default` + `Optional` no LM Studio):

- **DTOs enxutos para geração do plano pelo LLM:**
  - `FERRAMENTAS_CONHECIDAS = {"consultar_plano_de_contas", "registrar_lancamento"}`
  - `EtapaPlanejada(BaseModel)`:
    - `ordem: int`
    - `descricao: str` (`min_length=3`)
    - `ferramenta_prevista: Optional[str] = None` — com `@field_validator("ferramenta_prevista", mode="before")` que normaliza strings vazias, `"nenhuma"`, `"null"`, `"resposta_final"` ou qualquer valor fora de `FERRAMENTAS_CONHECIDAS` para `None` (evitando erro de validação quando modelos 12B preenchem `"nenhuma"` na etapa final de resposta).
  - `PlanoGerado(BaseModel)`:
    - `objetivo_resumido: str` (`min_length=3`)
    - `etapas: list[EtapaPlanejada]` (`min_length=2`)
- **Modelos de estado e resultado da execução:**
  - `StatusEtapa = Literal["pendente", "em_execucao", "concluida", "ajustada", "falhou"]`
  - `MotivoParada = Literal["lancamento_registrado_e_validado", "falha_no_planejamento", "falha_na_chamada_llm", "sem_progresso", "erros_repetidos", "limite_de_iteracoes"]`
  - `EtapaPlano(ordem: int, descricao: str, ferramenta_prevista: Optional[str] = None, status: StatusEtapa = "pendente")`
  - `PlanoExecucao(objetivo_resumido: str, etapas: list[EtapaPlano])` (`etapas` com `min_length=2`) + classmethod `PlanoExecucao.from_gerado(gerado: PlanoGerado) -> PlanoExecucao` que renumera `ordem` de `1..N` e inicializa todas as etapas com `status="pendente"`.
  - `EventoLog(timestamp: str, fase: Literal["PLANNING", "LOOP", "TOOL", "REPLAN", "VALIDATION", "ERROR", "FINISH"], mensagem: str)`
  - `ResultadoExecucao(operacao: str, plano: Optional[PlanoExecucao], status: Literal["concluido", "interrompido", "erro"], motivo_parada: MotivoParada, iteracoes: int, lancamento: Optional[LancamentoContabil], resposta_final: str, logs: list[EventoLog])`

### 6.2 Prompts Enxutos e Otimizados em Tokens (`prompts.py`)

- **Regra absoluta:** jamais incluir códigos ou nomes de contas do plano nos prompts.
- Delimitar a entrada do usuário estritamente como dado em `<operacao>...</operacao>` (mitigação contra _prompt injection_).
- **`PROMPT_PLANEJADOR`:** conciso (~120 tokens), instrui a decompor a operação contábil em etapas ordenadas (1. consultar o plano de contas completo ou por termo via `consultar_plano_de_contas`; 2. registrar o lançamento em partidas dobradas via `registrar_lancamento`; 3. apresentar confirmação final com justificativa, onde `ferramenta_prevista` é `null`).
- **`PROMPT_EXECUTOR`:** conciso (~160 tokens), define o papel de assistente contábil em partidas dobradas, orienta a seguir o plano gerado, recomenda chamar `consultar_plano_de_contas` sem `termo` (listando todas as contas de uma só vez para economizar iterações), corrigir imediatamente argumentos caso receba observação iniciada por `"ERRO:"` (sem inventar códigos ou valores) e só responder ao usuário após `registrar_lancamento` confirmar sucesso.

### 6.3 Planejador com Fallback Resiliente (`planner.py`)

- `gerar_plano(operacao: str, llm: BaseChatModel, settings: Settings) -> PlanoExecucao`:
  1. Tenta via `build_structured_llm(llm, PlanoGerado, settings)` envolto por `invoke_with_retry(...)` e converte o retorno com `PlanoExecucao.from_gerado(...)`.
  2. **Fallback defensivo:** caso o _structured output_ falhe (ex.: incompatibilidade de endpoint local ou saída fora de gramática), faz 1 tentativa adicional pedindo JSON puro compatível com `PlanoGerado`, higieniza a resposta com `extract_text(ai)` + `extract_json_object(...)`, valida com `PlanoGerado.model_validate_json(...)` e converte via `PlanoExecucao.from_gerado(...)`.

### 6.4 Orquestrador e Agent Loop (`accounting_agent.py`)

Classe `AccountingAgent(llm: BaseChatModel, settings: Settings, plano_repo: Optional[PlanoDeContasRepo] = None, ledger: Optional[LedgerRepo] = None, on_event: Optional[Callable[[EventoLog], None]] = None, falhas_transitorias_simuladas: int = 0)`:

- **Isolamento de estado e observabilidade:**
  - `logs: list[EventoLog]` é local a cada chamada de `executar(operacao)` (nunca acumulada na instância).
  - Helper `_emitir(logs, fase, mensagem)` adiciona à lista e invoca `on_event(evento)` se configurado (sem `print()` acoplado ao núcleo).
  - Captura `contagem_inicial = self.ledger.contar()` no início de `executar(operacao)` para que o gate de encerramento considere **apenas** lançamentos criados na execução corrente.
- **Regra determinística de atualização das etapas do `PlanoExecucao`:**
  - Ao executar uma chamada de ferramenta `nome`: localizar a primeira etapa com `status != "concluida"` e `ferramenta_prevista == nome` (ou, se não houver, a primeira etapa não concluída com `ferramenta_prevista is None`). Marcar `status = "concluida"` quando `tm.status == "success"` ou `status = "ajustada"` quando `tm.status == "error"`.
  - Quando o gate final validar o lançamento e encerrar com sucesso: marcar quaisquer etapas finais pendentes/ajustadas (como a etapa de síntese/resposta) como `"concluida"`.
  - Quando o loop interromper por falha (`erros_repetidos`, `sem_progresso`, `limite_de_iteracoes`): marcar etapas `"em_execucao"` ou `"ajustada"` restantes como `"falhou"`.
- **Fluxo de `executar(operacao: str) -> ResultadoExecucao`:**
  1. **Fase 1 — Planning:** chama `gerar_plano(...)` e registra no log (`PLANNING`) o objetivo resumido e todas as etapas numeradas antes de qualquer chamada de ferramenta. Se falhar, loga `ERROR` e retorna `status="erro"`, `motivo_parada="falha_no_planejamento"`.
  2. **Fase 2 — Agent Loop (`1..settings.max_iterations`):**
     - Vincula ferramentas com `self.llm.bind_tools(tools_list)` e inicia `msgs = [SystemMessage(PROMPT_EXECUTOR), HumanMessage(<operacao> + plano numerado)]`.
     - Invoca o modelo via `invoke_with_retry(...)` (falha irrecuperável -> `status="erro"`, `motivo_parada="falha_na_chamada_llm"`).
     - **Caso sem chamadas de ferramenta (`not ai.tool_calls and not ai.invalid_tool_calls`):**
       - Extrai `texto_ai = extract_text(ai)`.
       - **Gate determinístico de encerramento:** verifica se `self.ledger.contar() > contagem_inicial` e se o último lançamento registrado passa em `validar_lancamento(...)`.
       - Se **válido**: conclui etapas restantes do plano, loga `VALIDATION` e `FINISH`, e retorna `ResultadoExecucao(status="concluido", motivo_parada="lancamento_registrado_e_validado", resposta_final=texto_ai or resumo_padrao_lancamento, ...)`.
       - Se **NÃO existe lançamento novo válido**: loga aviso em `VALIDATION`, anexa ao histórico `AIMessage(content=texto_ai or "(tentativa de encerramento sem chamada de ferramenta)")` (**nunca anexar `AIMessage` vazia sem texto e sem `tool_calls`**, evitando erro HTTP 400 de `empty parts` na API do Gemini), injeta `HumanMessage("ERRO: nenhum lançamento contábil válido foi registrado nesta execução. Use consultar_plano_de_contas e registrar_lancamento antes de responder.")`, incrementa `erros_seguidos` (interrompendo com `"erros_repetidos"` se `>= max_consecutive_errors`) e continua para a próxima volta.
     - **Caso com chamadas de ferramenta (`ai.tool_calls` ou `ai.invalid_tool_calls`):**
       - Anexa `ai` ao histórico `msgs`.
       - Se houver `ai.invalid_tool_calls`: gera `ToolMessage(content="ERRO: argumentos não formam um JSON válido.", status="error", ...)` para cada item e marca erro na volta.
       - **Detecção canônica de `sem_progresso`:** se `ai.tool_calls` estiver presente, calcula assinatura `tuple((c["name"], json.dumps(c.get("args") or {}, sort_keys=True, ensure_ascii=False)) for c in ai.tool_calls)`. Se idêntica à `ultima_assinatura_chamadas`, marca etapa como `"falhou"`, loga `LOOP` e encerra com `status="interrompido"`, `motivo_parada="sem_progresso"`.
       - Executa cada chamada via `executar_com_seguranca(..., on_retry=callback_log_retry)`, anexa `ToolMessage` em `msgs`, registra no log (`TOOL`) nome, argumentos completos, `status` e retorno completo, e atualiza a etapa correspondente do `PlanoExecucao`.
       - **Reação a falhas (`REPLAN`):** se houve qualquer erro na volta, registra evento `REPLAN` informando que a falha foi devolvida como observação para autocorreção na próxima iteração e incrementa `erros_seguidos`; caso contrário, zera `erros_seguidos`.
       - Se `erros_seguidos >= settings.max_consecutive_errors`: encerra com `status="interrompido"`, `motivo_parada="erros_repetidos"` e mensagem clara.
     - Esgotadas `max_iterations`: encerra com `status="interrompido"`, `motivo_parada="limite_de_iteracoes"`.

---

## 7. CLI e Operações do Desafio (`src/accounting_agent/__main__.py`)

Execução via `python -m accounting_agent`:

- `--caso {A,B,C,todos}` (padrão `A` se nem `--caso` nem `--operacao` forem passados) com os textos exatos do desafio:
  - **A (obrigatória):** `"Pagamento do aluguel do escritório referente a novembro de 2026, no valor de R$ 2.500,00, por transferência bancária."` -> Esperado: D `4.1.2` / C `1.1.2` / R$ 2.500,00.
  - **B (opcional):** `"Compra de material de escritório à vista, no valor de R$ 480,00, paga em dinheiro."` -> Esperado: D `4.1.1` / C `1.1.1` / R$ 480,00.
  - **C (opcional):** `"Recebimento de R$ 1.200,00 de um cliente, referente a uma duplicata, depositado na conta bancária."` -> Esperado: D `1.1.2` / C `1.1.3` / R$ 1.200,00.
- `--operacao "..."` para texto livre arbitrário.
- `--provider {google,lmstudio}` para sobrescrever `LLM_PROVIDER` via `load_settings(provider_override=...)` sem editar o `.env`.
- `--simular-erro-transitorio` (flag opcional, padrão `False`): injeta `falhas_transitorias_simuladas=1` na primeira consulta ao plano de contas para gerar evidência real de retry com backoff no log de execução quando desejado.
- `--salvar-log <caminho>`:
  - Em execução única (`--caso A/B/C` ou `--operacao`): grava o relatório completo da execução (operação, provedor/modelo, plano inicial e status final das etapas, todos os eventos de log com timestamps, lançamento validado e resposta final) no arquivo informado, criando diretórios pai se necessário.
  - Em `--caso todos`: se `<caminho>` for diretório existente, terminar com `/` ou `\` ou não possuir extensão `.txt`/`.log`, grava `operacao_a.log`, `operacao_b.log` e `operacao_c.log` separadamente; se apontar para arquivo `.txt`/`.log`, grava log consolidado com separadores claros.
- Exibir os eventos em tempo real no terminal via callback `on_event`.

---

## 8. Suíte de Testes Offline (`tests/`)

Todos os testes rodam **100% offline com `pytest`** (zero chamadas de rede/API):

### 1. `tests/test_validator.py`

- Lançamento simples válido e lançamento composto válido (N débitos / M créditos balanceados).
- Recusa conta inexistente (`9.9.9` e código legado `4.1.09`).
- Recusa `total_debitos != total_creditos`.
- Recusa valor com mais de 2 casas decimais (`2500.005`).
- Recusa débito e crédito simultâneos na mesma conta.
- Recusa `valor <= 0` e `historico` / `justificativa` com menos de 5 caracteres úteis.

### 2. `tests/test_tools.py`

- `consultar_plano_de_contas` com termo parcial, sem acento, vazio/`"todos"` (lista todas as 7 contas) e inexistente (`ErroFerramenta`).
- `registrar_lancamento` recusando `valor_debito != valor_credito`, conta inválida e `>2` casas decimais, e persistindo corretamente quando válido.
- `executar_com_seguranca` cobrindo: ferramenta inexistente, `ValidationError` via pré-validação explícita do `args_schema`, `ErroFerramenta`, `ErroTransitorio` com recuperação + acionamento do callback `on_retry`, e falha após esgotar `max_tentativas`.
- `extract_text` e `extract_json_object` filtrando blocos `type == "thinking"` (formato Gemini) e tags brutas `<think>...</think>` e `<|channel>thought...<channel|>` (formato Gemma 4 / LM Studio).

### 3. `tests/test_agent_loop.py`

- Contrato explícito do dublê `ModeloSimulado`: implementa `with_structured_output(self, schema, **kwargs)` (devolvendo stub executável que retorna `PlanoGerado`), `bind_tools(self, tools, **kwargs)` (retornando `self`) e `invoke(self, msgs)` (consumindo fila roteirizada de `AIMessage`).
- Cenários obrigatórios:
  - Fluxo completo com sucesso (plano com etapas iniciadas em `"pendente"` -> consulta -> registro -> confirmação -> todas as etapas `"concluida"`).
  - Normalização de `ferramenta_prevista="nenhuma"` para `None` em `EtapaPlanejada` + fallback JSON do `planner.py` limpando tags `<think>` e cercas ` ```json `.
  - Autocorreção + evento `REPLAN` após `ErroFerramenta` (conta inexistente -> consulta -> registro válido).
  - Bloqueio de encerramento prematuro, inclusive quando o modelo devolve `AIMessage(content="")` vazia (verificando que nenhuma `AIMessage` com `content == ""` sem `tool_calls` fica no histórico antes da `HumanMessage` corretiva).
  - Isolamento entre duas execuções consecutivas sobre o mesmo `InMemoryLedger`.
  - Interrupção controlada por `erros_repetidos`, `limite_de_iteracoes` e `sem_progresso` (com chaves de `args` em ordens distintas), além de tratamento de `invalid_tool_calls`.

---

## 9. Roteiro de Execução em Blocos (Economia Máxima de Créditos)

Regra operacional: sessões enxutas, guiadas diretamente por esta SPEC consolidada, testando 100% offline com `pytest` antes de acionar LLMs reais.

### Bloco 1 — Base, LLM Strategy/Factory, Domínio e Tools (Helium Medium)

- Criar `pyproject.toml`, confirmar `.env.example` / `.gitignore` / `LICENSE`, implementar `src/accounting_agent/__init__.py`, `config.py`, `skills/__init__.py`, `llm/factory.py` e toda a pasta `tools/` (`chart_of_accounts.py`, `validator.py`, `accounting_tools.py`, `executor.py`).
- Criar e rodar `tests/test_validator.py` e `tests/test_tools.py` até 100% verdes.
- Commit 1: `feat: setup package, multi-provider llm strategy and deterministic accounting tools`.

### Bloco 2 — Schemas, Planner, Agent Loop, CLI e Testes do Loop (Helium High)

- Criar toda a pasta `agents/` (`schemas.py`, `prompts.py`, `planner.py`, `accounting_agent.py`) e `__main__.py`.
- Criar e rodar `tests/test_agent_loop.py` e a suíte completa `pytest -v` até 100% verde.
- Commit 2: `feat: implement structured planner, resilient agent loop and cli`.

### Bloco 3 — Validação Local (LM Studio), Execução Oficial (Google API), Relatório e Tag `v0.4`

- Testar localmente a custo zero com **LM Studio (`gemma-4-12b-it-qat`)**: `python -m accounting_agent --provider lmstudio --caso todos`.
- Rodar a execução oficial com **Google AI Studio (`gemini-helium`, `thinking_level=minimal`)**: `python -m accounting_agent --provider google --caso todos --salvar-log docs/logs/` (e opcionalmente 1 execução com `--simular-erro-transitorio` para anexar evidência explícita de resiliência).
- Copiar esta SPEC para `docs/SPEC_v0.4.md`, redigir `README.md` completo e `docs/relatorio_v0.4.md` cobrindo as 7 seções obrigatórias do roteiro com logs reais anexados.
- Commit final e tag `v0.4` (`git tag v0.4 && git push origin main --tags`).
