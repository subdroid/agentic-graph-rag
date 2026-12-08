# agentic-graph-rag: Medha
 
**Medha is an agentic RAG system built from scratch in LangGraph. I'm using it to learn the real engineering problems of agentic retrieval by building every piece myself instead of reaching for a framework's ready-made RAG chain.**
 
> 🚧 Work in progress. The search agent, the deep agent and the orchestration graph are built. The graph store and the interactive CLI are next.
 
## How it works
 
```
START → start_run → search ──check──hit──────────────────────────┐
                      ▲          │                               │
                      │        miss                              ▼
                      │          ▼                          synthesize → END
                      │     deep_search ──out of iterations──────▲
                      │          │
                      └── reformulate
```
 
1. **Search agent:** plans sub-queries, fans them out **in parallel** (LangGraph `Send`), runs web search, then **verifies** each result against the question and **refines** the query if verification fails.
2. **Deep agent:** if search finds nothing verified, it extracts the named entities from the question and looks each one up in parallel.
3. **Reformulate:** turns what the deep agent learned into a better query and loops back (up to `MAX_ITERATIONS = 2`).
4. **Synthesize:** writes the final answer from `findings.md`, a running log of everything every agent found across all iterations.
 
All prompts are versioned text files (`prompts/<step>/v1.txt`: plan, verify, refine, NER, reformulate, synthesize), so prompt changes can be tracked and compared.
 
## Run
 
```bash
cd src
pip install -r requirements.txt
 
# Any OpenAI-compatible chat endpoint works.
# Set the endpoint and model in llm_utils/llm_wrapper.py, and the key in llm_utils/.env:
echo "GCP_QWEN3_30B_API_KEY=..." > llm_utils/.env
 
python orchestrator/orchestrator.py     # prompts for a question
```
 
## Layout
 
```
src/
├── orchestrator/   LangGraph state machine + findings log
├── search/         search agent (plan → parallel research → verify/refine), deep agent, web search
├── prompts/        versioned prompts per step
├── llm_utils/      async OpenAI-compatible client
└── medha.py        interactive CLI (in progress)
```
 
## Roadmap
- [ ] Persist findings into a graph store, so Medha "learns" across questions
- [ ] Retrieval from the graph before going to the web
- [ ] Interactive CLI (`medha.py`)
- [ ] Evaluation set and answer-quality tracking
 
