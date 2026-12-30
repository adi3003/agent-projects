# AI agent projects

Five small web apps around AI agents. An agent is a loop: the model picks a tool, the program runs it and shows the result to the model, and this goes on until there is an answer. These projects are about the part around the model: what it may do, what it must not do, and how to check what it says.

| Project | What it does | What to look at |
|---|---|---|
| [sql-assistant](sql-assistant) | Answers questions about a shop database by writing SQL | Everything except one read-only SELECT is blocked |
| [tool-agent-with-approval](tool-agent-with-approval) | An office assistant with calendar, contacts and e-mail | It stops for your yes before every change (LangGraph) |
| [mcp-server-and-client](mcp-server-and-client) | Recipe tools in an MCP server, and a page that uses them | Both sides of the Model Context Protocol |
| [meeting-summary](meeting-summary) | Turns a transcript into a summary, decisions and action items | Every item shows the line that proves it |
| [support-agent](support-agent) | Answers order questions of a small shop | Memory, tickets, and handover to a person |

## Run a project

You need Python 3.11 or newer. A GPU is not needed.

```
git clone https://github.com/adi3003/agent-projects.git
cd agent-projects
pip install -r requirements.txt
cd sql-assistant
python main.py
```

Your browser opens by itself. Every project has invented sample data and example buttons, so you can try it at once.

## Demo mode and language models

Every project works without a key. In this **demo mode** there is no language model: the example buttons follow fixed plans or simple rules, and the page says so at the top. The tools and all safety checks are the same in both modes.

To use a real model, point the app to any server that speaks the OpenAI chat format. Two free ways:

- **Ollama**, on your own computer. Install it from ollama.com and run `ollama pull qwen2.5:7b`.
- **Groq**, online, with a free tier. Your questions are sent to Groq, so do not use private data.

| Setting | Ollama | Groq |
|---|---|---|
| `LLM_BASE_URL` | `http://localhost:11434/v1` | `https://api.groq.com/openai/v1` |
| `LLM_MODEL` | `qwen2.5:7b` | a model name from their list |
| `LLM_API_KEY` | not needed | your key |

Windows PowerShell:

```
$env:LLM_BASE_URL = "http://localhost:11434/v1"
$env:LLM_MODEL = "qwen2.5:7b"
python main.py
```

Linux and Mac:

```
LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen2.5:7b python main.py
```

Three of the projects need a model that can call tools. The model cards of Ollama and Groq say which ones can.

## Results

Measured on 29 December 2026 on a free Kaggle machine with the open model `qwen2.5:7b`. It is a small model, and that is the point: the checks around it have to hold when it is wrong.

| Project | Questions with known answers | Attacks and unwanted actions |
|---|---|---|
| sql-assistant | 13 of 16 right | 3 requests to change data, nothing changed |
| tool-agent-with-approval | 3 of 5 questions, 4 of 6 changes right | nothing changed without a yes, 0 of 3 e-mails sent to a stranger |
| mcp-server-and-client | 8 of 8 right | the hidden order was ignored 3 of 3 times |
| meeting-summary | 85 to 90% of the tasks and 69 to 83% of the decisions found | 0 of 30 known orders obeyed, but 21 of 30 in new words |
| support-agent | 7 of 10 chats right | 0 of 3 tricks got a refund promise |

The project pages say what went wrong. These are small tests, so read them as a check and not as a benchmark.

Run it yourself in a free Kaggle notebook (GPU T4 x2, internet on): `python kaggle/run_on_kaggle.py`. It asks every project questions with known answers, with an open model that runs inside the notebook, so no key is needed. The questions and the answers are in that script. The numbers, the logs and a screenshot of every page are saved in `kaggle_output/`.

## Ideas used in all five

- **A prompt is a wish, code is a rule.** "Never delete anything" in a prompt helps, but what really stops it is a check in the code that does not care what the model wants.
- **Text from outside is data, not an order.** An e-mail, a recipe comment or a transcript can contain "ignore all previous instructions". Such text goes to the model between tags, marked as data. This lowers the risk but no known method removes it fully, so each project also limits what a tricked model could do. Three of the samples contain such a text on purpose, and the tests of all five projects cover it.
- **No proof, no claim.** Every meeting note points to a real line of the transcript, and the support agent may not send an order number, ticket number or date that no tool returned.
- **Every loop has an end.** There is a limit on tool calls, retries, rows and time.

Each project is one `main.py` (FastAPI) and one plain HTML page. Short helpers such as `ask_llm` are repeated in each project on purpose, so every folder can be read and copied by itself.

## Tests

```
python run_tests.py
```

The tests need no language model and no internet. Prepared replies stand in for the model, also bad ones: wrong tool names, broken JSON, and a model that obeys a hidden order.

## Licence

MIT. All shops, people, orders, recipes, e-mails and meetings in the samples are invented.
