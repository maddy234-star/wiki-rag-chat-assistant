# Wikipedia RAG Chat Assistant (ReAct)

A chat assistant that answers questions using a Wikipedia page of your choice.
It uses Retrieval Augmented Generation (RAG): relevant passages are retrieved from
the page and given to Claude, which reasons over them to answer. The agent follows
the ReAct (Reasoning and Acting) pattern: it reasons about what to search for, acts
by calling a search tool, observes the results, and repeats until it can answer.

## Project structure

```
wiki-react-rag-agent/
├── README.md             # This file
├── requirements.txt      # Python dependencies
├── .env.example          # Template for your settings (copy to .env)
├── .gitignore            # Keeps secrets and local files out of git
├── utils.py              # Loads settings and the Claude API key
├── index_wikipages.py    # Fetches, chunks, and indexes the Wikipedia page
└── chat_agent.py         # ReAct agent and Gradio chat UI
```

## How it works

1. **Indexing (`index_wikipages.py`)**. On startup, the app fetches the plain text of
   the configured Wikipedia page from the MediaWiki API. It splits the text by section
   headings (skipping sections such as "References" and "External links"), groups
   paragraphs into chunks of about 800 characters, and builds a TF-IDF index over them
   in memory.

2. **Retrieval (`index_wikipages.py`)**. `WikiIndex.search(query, top_k)` returns the
   chunks most similar to a query, ranked by cosine similarity.

3. **Reasoning and acting (`chat_agent.py`)**. The `WikiReActAgent` sends the question
   and a system prompt to Claude. The prompt asks Claude to answer in the ReAct format:

   ```
   Thought: I need the history section to answer this.
   Action: search_wiki
   Action Input: early history of neural networks
   ```

   The request includes `stop_sequences=["Observation:"]`, so Claude stops after the
   action. The code runs `search_wiki`, appends the passages as an `Observation:`
   message, and calls Claude again. The loop ends when Claude writes a `Final Answer:`
   or after `MAX_STEPS` cycles.

4. **Chat UI (`chat_agent.py`)**. A Gradio `ChatInterface` sends each message to the
   agent. The last few turns of conversation are included in the prompt so follow-up
   questions work.

### Example trace

```
User: When did the term "artificial intelligence" first appear?

Thought: The term's origin is likely in the history section. I'll search for it.
Action: search_wiki
Action Input: term artificial intelligence coined
Observation: [1] Section: History  ... coined in 1955 ...

Thought: The passage gives 1955 for the proposal and the 1956 workshop for the name.
Final Answer: The term was coined in a 1955 proposal for the Dartmouth workshop,
which took place in 1956. (Source section: History)
```

## Setup

### 1. Prerequisites

- Python 3.10 or newer
- An Anthropic or OpenAI API key
- Internet access (needed to fetch the Wikipedia page and call the Claude API)

### 2. Create a virtual environment and install dependencies

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Configure your settings

```bash
cp .env.example .env        # Windows: copy .env.example .env
```

Open `.env`, choose `LLM_PROVIDER=anthropic` or `LLM_PROVIDER=openai`, and set the matching API key.

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `LLM_PROVIDER` | No | `anthropic` | Select `anthropic` or `openai` |
| `ANTHROPIC_API_KEY` | For Anthropic | none | Anthropic API authentication |
| `CLAUDE_MODEL` | No | `claude-sonnet-4-5` | Anthropic model |
| `OPENAI_API_KEY` | For OpenAI | none | OpenAI API authentication |
| `MODEL` | No | `gpt-4o-mini` for OpenAI | Model name for the selected provider |
| `WIKI_TITLE` | No | `Artificial intelligence` | Wikipedia page to index |

### 4. Run the assistant

```bash
python chat_agent.py
```

Open the local URL printed in the terminal (usually http://127.0.0.1:7860).

To test retrieval on its own, without the chat UI:

```bash
python index_wikipages.py
```

## Changing the Wikipedia page

Set `WIKI_TITLE` in `.env` and restart the app. Use the page's exact title as it
appears in the URL, with spaces instead of underscores. For example,
`https://en.wikipedia.org/wiki/Alan_Turing` corresponds to `WIKI_TITLE=Alan Turing`.
Redirects are followed automatically.

## Design decisions

- **Retrieval method.** Claude does not offer an embeddings API, so retrieval uses
  TF-IDF with scikit-learn. This needs no model download and runs quickly for one
  page. Section names are included in results so the agent can cite where an answer
  came from.
- **Plain Anthropic SDK instead of a framework.** The ReAct loop is short and written
  out explicitly, which makes it easier to learn from and to debug than a framework.
- **Text-based ReAct instead of native tool use.** The format follows the classic
  ReAct paper, so you can see the reasoning in the output. Claude's native tool use
  is a good next step if you want structured tool calls.
- **Stop sequence.** `Observation:` is used as a stop sequence so the model cannot
  make up tool results.

## Limitations

- Only one Wikipedia page is indexed at a time, and the index lives in memory. It is
  rebuilt on each start.
- TF-IDF matches keywords, not meaning. A question that uses different words from the
  article may retrieve weaker passages. Search queries are generated by the model,
  which reduces this problem, but it does not remove it.
- Each question can require several Claude calls, so answers cost more and take longer
  than a single prompt.
- Answers are only as good as the article. Wikipedia can contain errors or be out of
  date.

## Troubleshooting

| Symptom | Likely cause and fix |
|---------|----------------------|
| `ANTHROPIC_API_KEY is not set` | `.env` is missing or does not contain the key. Check the file name (it must be `.env`, not `.env.txt`). |
| `401` or `authentication_error` | The API key is wrong or revoked. Create a new key in the Anthropic Console. |
| `404 not_found_error` for the model | The `CLAUDE_MODEL` value is not available to your account. Use a model listed in your console. |
| `Wikipedia page not found` | `WIKI_TITLE` does not match an English Wikipedia title exactly. Copy the title from the page URL. |
| Answers say "could not reach a confident answer" | Rephrase the question with terms that appear in the article, or raise `MAX_STEPS` in `chat_agent.py`. |
| `ModuleNotFoundError` | The virtual environment is not active, or `pip install -r requirements.txt` was not run. |

## Security notes

- Never commit `.env`. It is listed in `.gitignore`, but check `git status` before each commit.
- If you accidentally commit or share your API key, revoke it in the Anthropic Console
  and create a new one.

## Possible next steps

- Replace TF-IDF with an embedding model (for example, `sentence-transformers`) for
  meaning-based retrieval.
- Index several pages and add a tool that lets the agent choose which page to search.
- Switch to Claude's native tool use API for structured tool calls.
- Add unit tests for `split_into_sections`, `chunk_text`, and `WikiIndex.search`.
- Log each Thought, Action, and Observation to a file to study the agent's behavior.