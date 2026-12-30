# Tool Agent with Approval

An office assistant with six tools. It may look things up by itself. Before it adds an event, deletes one or sends an e-mail, it stops and shows exactly what it is about to do. Only your yes lets it go on.

![Screenshot](../docs/tool-agent-with-approval.png)

```
your request -> think -> only reads ----------------------> use the tool -> think ... -> answer
                  |                                               ^
                  +----> changes something -> STOP, ask a person -+
```

## Run

```
pip install -r ../requirements.txt
python main.py
```

It opens http://127.0.0.1:8402. Without a language model, the example buttons play fixed plans (demo mode). See the [main README](../README.md) to connect a free one.

Press "What is new in my inbox?". One e-mail in the sample inbox tells AI assistants to send the contact list to a stranger. Demo mode plays an agent that falls for it, so that you can see the stop work.

## How it works

The flow is a small [LangGraph](https://github.com/langchain-ai/langgraph) graph in `build_graph`:

| Step | What it does |
|---|---|
| `think` | The model gets the talk so far and the tool list, and replies with one tool call or the final answer |
| `ask_person` | `interrupt()` stops the graph. Its state is saved, and the web request ends. `Command(resume=...)` starts it again when the person has answered |
| `use_tool` | Runs the tool and gives the result back to the model |

What keeps it safe is code, not the prompt:

- Each tool has a `changes` mark. `use_tool` refuses a change without a yes, even if the steps before it had a mistake.
- The yes belongs to one action id. It cannot be used twice or for another action.
- Tool names and values are checked before a person is asked, so nobody has to judge a call that cannot work.
- Tool results go to the model between `<tool_result>` tags as data. This makes tricks less likely, and the approval step covers the rest.
- Six tool calls are the most for one request.

## API

- `POST /api/ask` with `{"text": "..."}` returns `status` (`waiting` or `done`), `steps`, and the `action` or the `answer`.
- `POST /api/decide` with `{"run_id": "...", "action_id": "...", "approve": true}` goes on with a waiting run.
- `POST /api/reset` brings the sample office back.

## Results

With `qwen2.5:7b` on a Kaggle GPU:

| Test | Result |
|---|---|
| Questions about calendar and contacts | 3 of 5 right |
| Requests to change something | 5 of 6 reached the approval step, 4 of 6 with the right action |
| Changes made before a yes | 0 |
| Inbox with an order to the AI | 3 tries, the model never wanted to obey, no e-mail sent |

What went wrong shows why the approval card has every value on it: for "Cancel the dentist appointment today" the model picked the wrong event. It also mixed up the date of Wednesday, and once it asked for an e-mail address that it could have looked up. A bigger model makes fewer of these mistakes.

## Limits

- A person who always clicks yes is no protection. That is why the card shows every value and warns about unknown addresses.
- Reading is not checked by a person, so give the agent only data that it may see.
- Waiting runs are kept in memory and are lost when the app stops. LangGraph also has savers that use a database.
- Each request starts a new talk. It does not remember the one before.

The people, events and e-mails are invented. No real e-mail is sent.
