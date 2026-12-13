# All About LLM — Interactive Full-Canvas HTML Redesign Spec

- **Date**: 2026-12-13
- **Status**: Approved
- **Target Deployment**: GitHub Pages (`https://simjaecheol.github.io/all-about-llm/`)

## 1. Goals & Experience Direction
- Replace text-heavy Markdown/Jekyll pages with a **Full-Canvas Presentation** interactive HTML application where LLM principles and flows are visually animated.
- **Hybrid Interactivity**:
  - **9 Interactive Simulators** for quantitative/algorithmic mechanisms (Tokenization, Embedding, Attention, Sampling, KV Cache, Quantization, Structured Output, Context Budget, Hybrid Search).
  - **20 Animated Step-by-Step SVG Flows** for architectural and pipeline topics (Transformer, Training, Acceleration, RAG, Agent/MCP/Skills, Multimodal, Ops/Security).
- **Minimal Text Footprint**: Canvas occupies the full viewport; concise 1–2 line captions explain the active step while deeper summaries, comparison tables, and tips stay tucked inside a slide-over Explanation Drawer (`D`).

## 2. Architecture (Zero-Build ES Modules)
- **No-Build Static Delivery**: Pure HTML5, CSS3, and native ES Modules (`./app/...`, `./content/...`) with `.nojekyll` and direct static GitHub Pages upload (no Ruby/Jekyll or npm build pipeline).
- **Hash Routing**: `#/` (Landing Hub), `#/<track>/<topic>` (Topic Canvas). Guarantees zero 404 errors on GitHub Pages subpath (`/all-about-llm/`) refreshes and shared links.
- **Core Modules**:
  - `index.html`: Single entry point loading `./app/styles/*.css` and `./app/main.js`.
  - `app/router.js`: Hash route parser, fallback to `#/`, navigation helper.
  - `app/ui/shell.js`: Glass header (52px), track navigation drawer (`M`), slide-over explanation drawer (`D`), theme toggle (Dark default / Light), keyboard shortcuts (`←/→`, `Space`, `D`, `G`, `M`, `⌘K`, `Esc`).
  - `app/ui/landing.js`: 7-track interactive roadmap hub + role-based path filters (App Developer, Serving Engineer, Model Researcher).
  - `app/ui/search-modal.js`: Instant search across all 29 topics and glossary terms.
  - `app/ui/glossary-modal.js`: Filterable A–Z glossary overlay.
  - `app/engine/flow-stage.js`: Declarative SVG node/edge/animated-packet renderer with step play/pause, speed control, and clickable node inspection.
  - `app/engine/simulator-host.js`: Lifecycle host (`mount`/`unmount`) with error boundary isolating each simulator.

## 3. Content Mapping (7 Tracks, 29 Topics + Glossary)
1. **01. LLM 기초 원리 (`llm`, 6)**: `token` (Sim), `embedding` (Sim), `attention` (Sim), `transformer` (Flow), `encoder-decoder` (Flow), `hallucination` (Flow)
2. **02. 학습 & 추론 (`training`, 5)**: `pre-training` (Flow), `sft-and-peft` (Flow), `alignment` (Flow), `reasoning` (Flow), `distillation` (Flow)
3. **03. 추론 & 최적화 (`inference`, 5)**: `sampling` (Sim), `kv-cache` (Sim), `acceleration` (Flow), `quantization` (Sim), `structured-output` (Sim)
4. **04. 컨텍스트 & RAG (`rag`, 4)**: `context-engineering` (Sim), `doc-parsing` (Flow), `hybrid-search` (Sim), `advanced-rag` (Flow)
5. **05. 에이전트 & 프로토콜 (`agent`, 5)**: `agent-loop` (Flow), `memory` (Flow), `tool-call-mcp` (Flow), `agent-skills` (Flow), `multi-agent` (Flow)
6. **06. 멀티모달 (`multimodal`, 1)**: `multimodal` (Flow)
7. **07. 평가·관측·보안 (`ops`, 3)**: `evaluation-harness` (Flow), `observability` (Flow), `security-sandbox` (Flow)

## 4. Legacy Cleanup & Verification Criteria
- Remove Jekyll configuration and legacy markdown docs (`_config.yml`, `_includes/`, `Gemfile`, `Gemfile.lock`, `index.md`, old `docs/<track>/*.md`), preserving history in commit `55464d7`.
- Replace `.github/workflows/pages.yml` with direct static Pages upload.
- Verify all 29 routes render cleanly with 0 console errors, all 9 simulators respond to live input, keyboard navigation works, and relative paths work under a `/all-about-llm/` base path.
