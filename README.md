# Obsidian RAG Agent

Agente RAG local e gratuito para consultar um vault Obsidian em Markdown. O
projeto usa Ollama para embeddings e geração de texto e ChromaDB para busca
vetorial persistente.

## O que o projeto faz

- Lê notas `.md` de um vault configurado.
- Filtra notas por perfil, pasta e tags.
- Extrai frontmatter, aliases, tags e wikilinks sem modificar as notas.
- Divide o conteúdo em chunks e cria embeddings locais.
- Combina busca vetorial e textual, aplica limiar de distância e boosts conservadores.
- Gera respostas em português com evidências e limitações explícitas.
- Produz relatórios locais de qualidade do vault.

## O que o projeto não faz

- Não cria, edita, move, renomeia ou remove notas.
- Não escreve frontmatter nem corrige wikilinks automaticamente.
- Não envia o vault para serviços externos.
- Não substitui backup ou controle de versão do vault.
- Não garante resposta quando as notas não contêm evidência suficiente.

## Arquitetura

1. `index_vault.py` lê o perfil selecionado e gera embeddings via Ollama.
2. Os chunks e metadados são persistidos em uma coleção local do ChromaDB.
3. `chat_vault.py` decompõe a pergunta, combina candidatos vetoriais e textuais,
   filtra por distância e gera a resposta.
4. `vault_report.py` analisa o vault em modo somente leitura e grava o relatório
   fora dele.
5. `eval_rag.py` executa perguntas privadas e grava métricas em `reports/`.

O perfil `lore` usa a coleção principal. Perfis adicionais usam coleções
sufixadas para não misturar fontes com finalidades diferentes.

## Pré-requisitos

- Windows com WSL 2, ou Linux.
- Python 3.12 ou compatível.
- `python3-venv` e `curl`.
- Ollama com memória suficiente para os modelos escolhidos.

## Instalação no WSL

Na raiz do projeto:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

Ative a virtualenv novamente em cada terminal com:

```bash
source .venv/bin/activate
```

## Ollama e modelos

Instalação oficial no Linux/WSL:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Inicie o serviço e baixe os modelos padrão:

```bash
ollama serve
ollama pull embeddinggemma
ollama pull qwen3:8b
```

O serviço pode já ser iniciado automaticamente pela instalação. `ollama list`
mostra os modelos disponíveis.

## Configuração

Crie a configuração local a partir do exemplo versionado:

```bash
cp config.example.yaml config.yaml
```

Edite somente o `config.yaml`. Ele é ignorado pelo Git e pode conter o caminho
real do vault. No WSL, use `/mnt/c/...`; caminhos Windows como
`C:\Users\...` também são convertidos automaticamente.

Os campos principais controlam modelos, chunking, quantidade de candidatos,
limiar de distância, quantidade mínima de evidências e perfis de indexação.

As opções de recuperação avançada são:

```yaml
hybrid_search: true
parent_window: 1
wikilink_expansion: true
max_wikilink_expansions: 3
max_subqueries: 8
```

### Perfis

- `lore`: conteúdo narrativo principal; exclui modelos, links pendentes,
  relatórios e tags técnicas.
- `all`: inclui conteúdo útil atual ou futuro, mantendo exclusões técnicas.
- `support`: consulta links pendentes e relatórios apenas quando solicitado.

## Indexação

Com o Ollama ativo:

```bash
python3 index_vault.py --profile lore
```

A nova coleção é construída separadamente e só substitui a anterior após
concluir. Uma falha de leitura ou embedding preserva o índice existente.

Para outros perfis:

```bash
python3 index_vault.py --profile all
python3 index_vault.py --profile support
```

## Conversar com o vault

```bash
python3 chat_vault.py --profile lore "Quem é o Personagem Exemplo?"
```

A resposta contém quatro seções: resposta baseada nas notas, evidências,
limitações e notas consultadas. Sem evidência suficiente, o agente recusa a
afirmação em vez de recorrer a conhecimento geral.

### Diagnóstico

`--debug` e `--show-context` são equivalentes. Eles mostram modelos, perfil,
subconsultas, origem dos candidatos, distâncias, score reranqueado, boosts,
ambiguidades, expansões, chunks auxiliares, paths e prévias:

```bash
python3 chat_vault.py --profile lore --debug "O que aconteceu no Evento Exemplo?"
python3 chat_vault.py --profile lore --show-context "Quem governa o Local Exemplo?"
```

### Verificação opcional

`--verify` faz uma segunda chamada local ao modelo para remover ou qualificar
afirmações sem apoio explícito:

```bash
python3 chat_vault.py --profile lore --verify "Como duas facções estão relacionadas?"
```

Essa opção aumenta o tempo de resposta. Se a verificação falhar, o rascunho não
é apresentado como resposta verificada.

## Como funciona a recuperação híbrida

- A pergunta original é complementada por entidades e pares de entidades,
  respeitando `max_subqueries`.
- A busca textual considera título, arquivo, aliases, path, wikilinks e corpo.
- Todos os candidatos, inclusive textuais, precisam passar por `max_distance`.
- `parent_window` inclui chunks vizinhos como contexto auxiliar. Eles não são
  citáveis e não contam como evidência principal.
- A expansão por wikilinks consulta notas diretamente ligadas. Um destino
  ambíguo nunca é escolhido automaticamente.
- Contextos auxiliares não podem sustentar afirmações factuais sozinhos.

## Avaliação privada

Copie o exemplo público e substitua as entidades fictícias somente no arquivo
local ignorado:

```bash
cp eval/private_questions.example.yaml eval/private_questions.yaml
python3 eval_rag.py --profile lore
python3 eval_rag.py --profile lore --verify
python3 eval_rag.py --profile lore --limit 5
python3 eval_rag.py --profile lore --id personagem_aurora
```

O arquivo `eval/private_questions.yaml` pode revelar entidades e relações do
vault e nunca deve ser commitado. Arquivos `eval/*.private.yaml` também são
ignorados. O exemplo versionado deve conter apenas dados fictícios.

O relatório privado é salvo em `reports/eval_report_<perfil>.md`:

- `PASS`: comportamento e expectativas verificáveis foram atendidos;
- `WARN`: resposta segura, mas parcial, ambígua ou com cobertura incompleta;
- `FAIL`: resposta indevida, recusa de caso respondível, evidência inválida,
  termo proibido ou erro de execução.

O relatório inclui apenas uma prévia curta da resposta. Um `FAIL` faz a CLI
retornar código `1`; somente `PASS/WARN` retorna `0`.

## Relatório do vault

```bash
python3 vault_report.py --profile lore
```

O relatório é gravado em `reports/`, fora do vault, e inclui distribuição por
pasta/type, frontmatter e tags ausentes, links quebrados ou ambíguos,
duplicidades, órfãs, notas grandes e exclusões do perfil. `reports/` é local e
não deve ser commitado.

## Testes

```bash
source .venv/bin/activate
python3 -m unittest discover -s tests -v
```

Os testes usam diretórios temporários e não acessam o vault configurado.

## Calibrar a recuperação

O ChromaDB usa distância `l2`: valores menores indicam maior proximidade.

- `max_distance` é o maior valor aceito como evidência.
- `min_relevant_chunks` define quando a resposta recebe alerta de contexto
  limitado.
- `top_k` limita quantos chunks reranqueados chegam ao modelo.

Procedimento recomendado:

1. Rode `--debug` com perguntas cuja resposta exista claramente no vault.
2. Repita com perguntas deliberadamente externas ao vault.
3. Reduza `max_distance` em passos de `0.05` se candidatos irrelevantes passarem.
4. Aumente-o com cautela se perguntas conhecidas forem rejeitadas.
5. Mantenha `min_relevant_chunks: 2`; consultas específicas podem usar um único
   chunk, mas receberão alerta.
6. Recalibre ao trocar o modelo de embeddings ou os parâmetros de chunking.

Não existe necessariamente um limiar perfeito. Para perguntas sensíveis,
combine diagnóstico, evidências obrigatórias e `--verify`.

## Segurança e privacidade

Nunca versione:

- o vault ou cópias dele;
- `config.yaml` ou `.env`;
- `reports/`;
- `eval/private_questions.yaml` e `eval/*.private.yaml`;
- `data/chroma/` ou bancos locais;
- backups, exports e logs.

O repositório versiona apenas código, testes, documentação, requirements e
`config.example.yaml`. Remover um arquivo do índice Git não o remove de commits
anteriores; antes de publicar um histórico que já continha dados privados, faça
uma limpeza de histórico separada.

## Troubleshooting

### Não foi possível conectar ao Ollama

Execute `ollama serve` e confirme com `ollama list`.

### Modelo não instalado

Execute `ollama pull <modelo>` usando os nomes definidos em `config.yaml`.

### Vault não encontrado

Revise `vault_path`, espaços, acentos e o mapeamento WSL `/mnt/c/...`.

### Banco ou coleção inexistente

Execute `python3 index_vault.py --profile <perfil>` antes da consulta.

### Resposta sem evidência

Use `--debug`. Confirme o perfil, observe as distâncias e ajuste o limiar apenas
se os chunks corretos estiverem sendo rejeitados.

### Consulta lenta

Modelos locais podem levar minutos em CPU. `--verify` faz duas gerações e é
naturalmente mais lento.

## Roadmap

- Indexação incremental por arquivo alterado.
- Comparação histórica de métricas de avaliação.
- Interface local opcional.
- Escrita no vault somente em uma versão futura, separada e com confirmação
  explícita; o projeto atual continuará read-only por padrão.
