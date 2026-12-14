# polish-llm-bench

Most LLM leaderboards measure English, yet teams choosing a model for Polish documents, summaries, form-filling
and tool calls need Polish numbers, with cost and latency next to quality. This is an open, reproducible
benchmark for that.

It has adapters, behind one interface, for Gemini (Vertex AI), Claude (Anthropic API or Amazon Bedrock), GPT
(OpenAI or Azure OpenAI), Llama and Mistral (Amazon Bedrock) and the Polish open models Bielik and PLLuM (any
OpenAI-compatible server, such as vLLM). It runs them on four Polish tasks and writes a leaderboard with quality,
cost per item and p50/p95 latency. `make demo` runs the whole pipeline offline; `make live` runs the leaderboard
on your accounts.

| Task | Data | Items | Metrics (primary in bold) |
|---|---|---|---|
| Reading comprehension | [PoQuAD](https://huggingface.co/datasets/clarin-pl/poquad) dev set, Polish Wikipedia contexts | 50 | **token F1**, exact match |
| Summarization | [EUR-Lex-Sum](https://huggingface.co/datasets/dennlinger/eur-lex-sum), Polish EU acts and their official summaries | 20 | **ROUGE-L**, chrF |
| Structured extraction | synthetic Polish documents (events, rentals, job offers, service requests) | 40 | **field-level F1** |
| Tool calling | synthetic Polish requests over 8 tools | 60 | **function-call accuracy** |

## Architecture

```mermaid
flowchart LR
    subgraph data["data/ (checksummed, see DATA.md)"]
        PQ["PoQuAD dev<br/>pinned revision"] --> FE["fetch + filters"]
        EL["EUR-Lex-Sum PL<br/>pinned revision"] --> FE
        GEN["synthetic generators<br/>seed 2026"] --> JS
        FE --> JS[("JSONL samples<br/>MANIFEST.json")]
    end
    JS --> TK["tasks<br/>Polish prompt, parse, score"]
    TK --> RN["runner<br/>threads, retries, resume"]
    PR["pricing.yaml<br/>dated list prices"] --> RN
    RN --> AD{{"provider adapters<br/>one ChatRequest interface"}}
    AD --> VX["Vertex AI: Gemini"]
    AD --> AN["Anthropic API or Bedrock: Claude"]
    AD --> OA["OpenAI or Azure OpenAI: GPT"]
    AD --> BR["Bedrock Converse: Llama, Mistral"]
    AD --> VL["OpenAI-compatible (vLLM): Bielik, PLLuM"]
    AD -.->|offline mode| FK["offline SDK clients<br/>+ heuristic baseline"]
    RN --> RC[("records.jsonl")]
    RC --> RP["report: Markdown, CSV, PNG"]
```

Each adapter turns the same `ChatRequest` (system prompt, user prompt, optional tools) into its provider's own
request - native function calling where the provider has it, or tools described in the prompt for servers without
it - and parses text, tool calls, token usage and refusals back. In offline mode the SDK client is swapped for an offline client
of the same shape, so the adapter's real request-building and parsing code still runs.

## Results

<!-- leaderboard:start -->
Every adapter runs end to end: `make demo` sends all four tasks through the real request-building and parsing code of each of the nine model configurations, offline, with 0 errors, and `make live` turns the same run into the leaderboard on your accounts. The reference baseline (rules, regular expressions and a Polish gazetteer, no LLM) sets the bar a model has to clear:

| # | Model | Polish score | QA EM | QA F1 | Summ. ROUGE-L | Summ. chrF | Extraction F1 | Tool-call acc. | $ / item | p50 s | p95 s | Errors |
|---|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | heuristic-baseline | 0.455 | 0.020 | 0.185 | 0.161 | 50.9 | 0.724 | 0.750 | 0 | 0.00 | 0.00 | 0 |

Items: qa 50, summarization 20, extraction 40, tool calling 60. Polish score = mean of the four primary metrics (QA F1, summarization ROUGE-L, extraction F1, tool-call accuracy). chrF is on a 0-100 scale. 95% bootstrap intervals are in `leaderboard.csv`.
<!-- leaderboard:end -->

## Run it

```bash
uv python install 3.12
uv sync --all-extras
make demo        # verify data, run every adapter offline, print the leaderboard (no keys)
make test        # the offline test suite
make lint
```

`make ci` runs lint, tests and the demo, the same steps as `.github/workflows/ci.yml`.

Useful commands:

```bash
uv run plbench models                       # each model and what live mode still needs for it
uv run plbench run --offline --limit 5         # quick smoke run, 5 items per task
uv run plbench report runs/<run-dir>        # leaderboard.md, leaderboard.csv, leaderboard.png
uv run plbench data verify                  # checksums and counts
uv run plbench data fetch --check           # rebuild the real samples from upstream (network)
```

### Live mode

1. Copy `.env.example` to `.env` and fill in what the models you want need; `uv run plbench models` shows what
   is still missing for each one. A run refuses to start, before any request, if something is missing.
   - Claude on the Anthropic API: `ant auth login`, or set `ANTHROPIC_API_KEY`.
   - Gemini on Vertex AI: `gcloud auth application-default login` and `GOOGLE_CLOUD_PROJECT`.
   - Bedrock (Claude, Llama, Mistral): `AWS_REGION` and an AWS profile or keys, with model access enabled in the
     Bedrock console for that region.
   - GPT: `OPENAI_API_KEY`, or the Azure OpenAI endpoint, key and deployment name.
   - Bielik and PLLuM: serve them on a GPU machine with vLLM (`vllm serve speakleash/Bielik-11B-v3.2-Instruct`,
     `vllm serve CYFRAGOVPL/PLLuM-12B-chat-2512`) and set `BIELIK_BASE_URL` / `PLLUM_BASE_URL`.
2. Run a subset or everything:

   ```bash
   make live MODELS=claude-opus-5-5,gemini-3.8-flash,gpt-6.2-sol
   ```

   Runs resume: rerunning into the same directory skips finished items, so an interrupted run costs nothing
   twice. One full pass is roughly 0.2-0.3 million input tokens per model; at list prices that is well under a
   dollar for the small models and a few dollars for the largest, plus reasoning tokens, which are billed as
   output.
3. To publish a live leaderboard: `uv run plbench report runs/live-<date> --out results --readme README.md`.

Model ids and prices live in `configs/models.yaml` and `configs/pricing.yaml`, each price with its source and the
date it was checked (2026-12-11). A model without a list price shows `n/a`, never a made-up number.

## How it is evaluated

- **Same prompt for every model**, in Polish, per task (`src/polish_llm_bench/prompts.py`). Temperature is 0
  for the open-weight models; Claude, GPT and Gemini run with their provider defaults (current Claude models
  reject sampling parameters). Per-model settings live in `configs/models.yaml`.
- **Reading comprehension.** SQuAD-style exact match and token F1 after Unicode normalization that keeps Polish
  letters. Polish inflects nouns, so a correct answer can differ from the text span by its ending ("kompilacją"
  vs "kompilację"); each question is scored against both the span and the dataset's inflected generative answer,
  taking the maximum.
- **Summarization.** ROUGE-L F1 on Unicode word tokens, and sacreBLEU chrF. A common ROUGE package's default
  tokenizer drops non-ASCII letters, so "łoś" (elk) and "oś" (axis) both become "o"; a test documents this and
  the implementation here avoids it. Models are asked for roughly the reference length, so length alone does
  not decide the score.
- **Extraction.** Field-level micro F1 with typed comparison (dates, times, amounts, integers, booleans, enums,
  city names in the nominative). A wrong value counts as both a false positive and a false negative. The
  documents carry distractors a careful reader resolves: the organizer's home city next to the event city, a
  registration deadline next to the event date, service charges next to the rent.
- **Tool calling.** A call is correct only with the right tool, every argument right, and nothing extra.
  Requests use relative dates ("pojutrze", "w najbliższą sobotę"), numbers as words ("dla czterech osób") and
  inflected city names ("w Gdańsku"); six requests should get no call at all. Free-text arguments match on
  4-letter stems, so "podlej kwiaty" counts for "podlać kwiaty".
- **Cost and latency.** Cost per item from the provider's reported token usage and the dated price table.
  Latency is the wall-clock time of the successful attempt; p50 and p95 per model.
- **Confidence intervals.** `leaderboard.csv` holds 95% bootstrap intervals for every primary metric. A difference
  inside those intervals is a tie.
- **Checks on the checks.** An oracle that returns the gold answers scores 1.0 on every primary metric, and a
  model that returns nothing scores 0, except on the tool-calling items where calling nothing is right (AT-5 in
  `SPEC.md`). Each adapter's request building and response parsing is tested against the real SDK, through a
  loopback HTTP stub or botocore's Stubber (AT-6).

## Roadmap

- Larger, stratified samples and a private held-out set refreshed over time.
- Human review of summaries plus a calibrated LLM judge for faithfulness, with paired significance tests
  between models.
- Several prompt variants per task, to separate model quality from prompt fit.
- Batch APIs and prompt caching for cheaper runs, with rate-limit scheduling per provider.
- OpenTelemetry tracing, versioned leaderboards and a nightly live smoke run in CI.

## Repository layout

```
SPEC.md            the contract: scope, interfaces, metrics, acceptance tests (AT-1 to AT-11)
CONTRIBUTING.md    setup, commands, conventions and the test gate
DATA.md            every dataset, its source, revision, checksum and license
configs/           models.yaml (registry), pricing.yaml (dated list prices)
data/              the samples + MANIFEST.json
src/polish_llm_bench/
  data/            Polish language tables, upstream sample builders, synthetic generators
  tasks/           one module per task: prompt, parsing, scoring
  metrics/         text metrics, field F1, tool-call matching, statistics
  providers/       adapters, heuristic baseline, offline clients for the demo
  runner.py, report.py, cli.py, config.py, pricing.py
tests/             acceptance tests (one per SPEC requirement) and unit tests
results/           the committed pipeline run
```

Changes start in `SPEC.md`, which defines the behavior and its acceptance tests; `CONTRIBUTING.md` covers setup
and conventions, and every change passes `make lint`, `make test` and `make demo`.

## License

Code: Apache-2.0 (`LICENSE`). Data: the two real samples keep their upstream licenses (CC BY-SA 4.0 in practice,
see `DATA.md`); the synthetic sets are Apache-2.0.
