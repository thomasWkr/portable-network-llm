# Portable Network LLM

Protótipo de TCC para avaliar respostas de suporte a redes ópticas em português, com execução local em Android e recuperação de trechos de documentação técnica. A [visão geral do projeto](docs/PROJECT_OVERVIEW.md) descreve o método e os experimentos.

## Perguntas do TCC

| Conjunto | Perguntas | Conteúdo |
| --- | ---: | --- |
| [Amplo (CSV)](input_sources/questions_broad.csv) | 50 | 40 sobre equipamentos, linhas ou marcas e 10 sobre redes PON, acesso e provisionamento |
| [Específico (CSV)](input_sources/questions_specific.csv) | 50 | Cenários técnicos sobre modelos identificados, incluindo instalações com vários equipamentos |

As planilhas incluem o enunciado, os metadados de equipamento, os critérios de completude, a resposta de referência e as referências a documentos e páginas. As respostas de referência servem à avaliação automatizada e ficam fora da entrada do modelo gerador.

## Experimento da versão final

- **Galaxy S26.** Cinco modelos locais responderam às 100 perguntas sem RAG, com até um bloco de evidência e com até três blocos. Foram 1.500 respostas medidas, com quatro threads, janela de 4.096 tokens e limite de 384 tokens de saída. Parte dos lotes com três blocos usou outra revisão do controlador.
- **Comparações.** O Galaxy S10 Lite executou o Qwen3.5 2B com um bloco. A comparação em nuvem usou o Gemini 3.6 Flash com as mesmas perguntas e sem evidências do índice local.
- **Avaliação.** Após a geração, o RAGAS 0.4.4 usou o Qwen3.5-9B Q4_K_M como juiz local. As métricas foram F1 factual, fidelidade e cobertura do contexto. Os testes locais também registraram latência, memória e, quando havia amostras válidas, energia estimada do aparelho.

## Reprodução

Execute os comandos Python na raiz do repositório com `python -m scripts.<pasta>.<módulo>`.

| Pasta | Função |
| --- | --- |
| [`scripts/corpus/`](scripts/corpus/) | Filtragem do catálogo e coleta de manuais |
| [`scripts/rag/`](scripts/rag/) | Preparação do codificador, indexação e busca |
| [`scripts/inference/`](scripts/inference/) | Obtenção dos pesos e geração de respostas |
| [`scripts/evaluation/`](scripts/evaluation/) | Experimentos locais, Gemini, métricas e RAGAS |
| [`scripts/mobile/`](scripts/mobile/) | Empacotamento para Android e telemetria |

1. Prepare o corpus, o codificador e o índice no computador. [Guia do RAG](docs/RAG.md#setup-and-rebuild)
2. Prepare os pesos e configure a execução sem conexão no Android via Termux e Debian. [Guia do teste no celular](docs/MOBILE.md#teste-completo-no-celular) · [Medição de energia](docs/ENERGY.md)
3. Execute a matriz de experimentos, resuma os registros e calcule as métricas de qualidade. [Avaliação com RAGAS](docs/RAG.md#score-benchmark-answers-with-ragas)

Para a comparação em nuvem, instale `google-genai` no ambiente Python, configure `GEMINI_API_KEY` e rode `python -m scripts.evaluation.run_gemini_questions --model gemini-3.6-flash`. O script usa as duas planilhas do repositório.

O corpus usado no TCC e o pacote móvel foram usados localmente para pesquisa. Os PDFs, o índice com trechos, os pesos e os registros de execução ficam fora do Git. A coleta abaixo ajuda a montar um corpus local. Uma nova coleta pode produzir um índice diferente do usado no TCC. [Direitos autorais e publicação](docs/DIREITOS_AUTORAIS.md)

## Coleta de manuais

Use o CSV filtrado para baixar os manuais dos equipamentos.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements/requirements-manuals.txt
.venv/bin/python -m scripts.corpus.download_manuals --limit 5
.venv/bin/python -m scripts.corpus.download_manuals
```

O coletor busca pelo modelo e pela combinação de marca e modelo. Ele verifica links diretos para PDFs, páginas de suporte ou de download e visualizadores de PDF incorporados. Por padrão, segue até dois níveis e 30 links por resultado (`--max-depth` e `--max-links`). A validação exige o identificador completo do modelo e contexto de redes, e rejeita documentos alheios ao tema, como os de câmeras, telefones e ferramentas. As menções à marca e os termos típicos de manuais são registrados como evidências opcionais, o que permite aceitar documentos de fabricantes OEM e fichas técnicas. Use `--strict-validation` para exigir ambos. A validação exige PDFs com texto pesquisável. Revise a versão de hardware de cada documento baixado antes de usá-lo.

Os manuais precisam estar disponíveis por HTTPS sem autenticação. O coletor confere cada candidato e cada redirecionamento com a lista `OFFICIAL_MANUAL_DOMAINS`, em `scripts/corpus/download_manuals.py`. A lista foi elaborada na revisão das fontes do corpus. Antes de adicionar um domínio, confirme que ele pertence ao fabricante ou à marca do produto. A verificação de origem é independente da análise dos avisos de direitos autorais e confidencialidade.

Os caminhos padrão são os seguintes.

- Catálogo em `input_sources/onts_onus_olts_roteadores_filtrados.csv`
- PDFs em `input_sources/manuals/`
- Relatório para retomada em `input_sources/relatorio_download_manuais.csv`
- Registro de buscas em `data/manuals_search.log`
- Fontes adicionais do RAG em `input_sources/other_sources/`

Na raiz do repositório, execute `python -m scripts.corpus.listCpes` para filtrar `input_sources/Produtos_Homologados_Anatel.csv`. Para usar outros caminhos no coletor, passe `--input`, `--output`, `--report` e `--log-file` conforme necessário.

```bash
.venv/bin/python -m scripts.corpus.download_manuals --retry-failed --workers 3 --delay 3 --limit 5
```

Ao retomar a coleta, o programa identifica os arquivos já baixados pela soma de verificação. Se um PDF tiver sido movido, o programa procura pelo nome no diretório de saída selecionado. Arquivos validados por regras anteriores passam por uma conferência da URL pública oficial antes de serem reutilizados. Use `--revalidate` para forçar a verificação local dos arquivos já conferidos pelas regras atuais. Arquivos rejeitados ficam disponíveis para revisão enquanto o coletor procura substitutos. Use `--retry-failed` para repetir as buscas que falharam. O relatório é salvo de forma atômica a cada equipamento processado.

Por padrão, o DDGS consulta os mecanismos de busca na ordem `yahoo,duckduckgo,brave,startpage,mojeek`, até que um deles retorne resultados. Uma falha de conexão suspende o uso daquele mecanismo por 120 segundos em todas as tarefas paralelas. Três respostas vazias consecutivas suspendem o uso por 60 segundos, pois o DDGS pode devolver resultados vazios ao atingir o limite de requisições. Nomes de mecanismos indisponíveis são rejeitados para evitar que o DDGS selecione outros automaticamente. Use `--backends` para escolher mecanismos compatíveis com a versão instalada. O coletor registra `search_error` quando todas as consultas falham por problemas de conexão e `not_found` quando conclui a busca sem encontrar um PDF compatível.

As buscas começam uma por vez, com o intervalo definido em `--delay` (1 segundo por padrão). O coletor usa três tarefas de download em paralelo por padrão. Os limites padrão são 8 segundos por requisição a um mecanismo (`--search-timeout`), 6 resultados por consulta (`--results`) e 40 MB por resposta (`--max-mb`). O coletor registra as consultas, as falhas e pausas dos mecanismos, os downloads e as evidências de validação. Durante a execução, as tarefas compartilham o cache dos resultados de busca, dos arquivos baixados e do texto extraído.

Para usar a API oficial do Brave, configure `BRAVE_API_KEY` e passe `--provider brave`. Essa opção é independente da busca Brave pelo DDGS, precisa ser selecionada explicitamente e pode consumir a cota paga da API.

O fluxo local de vetorização e busca indexa os PDFs de equipamentos e as fontes em `input_sources/other_sources/`. Ele usa vetores do E5 multilíngue, busca por palavras-chave no SQLite e referências às páginas dos documentos. Instale as dependências de `requirements/requirements-rag.txt` e use os módulos em `scripts/rag/prepare_rag_model.py` e `scripts/rag/rag_pipeline.py`. [Guia do RAG](docs/RAG.md)

Para testar o controlador de consultas, execute `.venv-rag/bin/python -m scripts.inference.llm_controller ask "Qual é a função da ONU?"`. O controlador gera respostas com citações às páginas. As execuções em lote registram as respostas brutas e as métricas para avaliação posterior. [Guia do protótipo Android](docs/MOBILE.md)

Use o RAGAS para pontuar as respostas registradas nos experimentos. [Guia de avaliação](docs/RAG.md#score-benchmark-answers-with-ragas)
