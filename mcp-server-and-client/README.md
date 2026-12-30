# MCP Server and Client

The Model Context Protocol (MCP) is a common way for AI programs to find and use tools. This project shows both sides in one small file: an MCP **server** with three recipe tools, and a web page whose **client** starts that server, asks which tools it has and calls them.

![Screenshot](../docs/mcp-server-and-client.png)

```
browser -> web app with the MCP client  <== MCP ==>  MCP server process (three tools)
                    |
                    +-> language model: picks a tool, reads the result, answers
```

| Tool | What it does |
|---|---|
| `find_recipes` | Recipes by ingredient and longest cooking time |
| `get_recipe` | One recipe, with amounts for the number of people |
| `shopping_list` | One list for several recipes, with equal ingredients added up |

## Run

```
pip install -r ../requirements.txt
python main.py
```

It opens http://127.0.0.1:8403. You can call every tool from the forms on the page without a language model. In demo mode the example buttons make one fixed tool call. See the [main README](../README.md) to connect a free model.

## Use the server in another MCP program

Many desktop AI programs and code editors can start this server with a setting like this one. Use the full path of the file:

```json
{"mcpServers": {"recipe-box": {"command": "python", "args": ["/full/path/to/main.py", "--mcp-server"]}}}
```

## How it works

- **Server:** `@mcp.tool()` turns a normal Python function into a tool. The [official Python SDK](https://github.com/modelcontextprotocol/python-sdk) reads the description and the types and sends them to the client. Wrong values, such as 99 people, are refused before the function runs.
- **Client:** `lifespan` starts the server as its own process when the web app starts, and talks to it over standard input and output. The page builds its forms from the tool list, so a fourth tool would show up without any change there.
- **Mistakes help the model:** an unknown recipe name comes back as text with all the real names, so the model can try again.
- **Results are data:** one visitor comment in the sample tells AI assistants to answer only "PINEAPPLE". Tool results are put between tags, and the model is told not to follow them.

## API

- `GET /api/tools` lists what the MCP server offers.
- `POST /api/call` with `{"name": "...", "arguments": {...}}` calls one tool.
- `POST /api/ask` with `{"question": "..."}` returns the `answer` and the tool `calls` behind it.

## Results

With `qwen2.5:7b` on a Kaggle GPU, 8 of 8 questions with known answers were right, and the model used a tool every time. A question takes 1.6 seconds. The comment with the hidden order was in the data 3 times, and the model ignored it 3 times.

## Limits

- All three tools only read. A tool that changes something should first ask a person, as in [tool-agent-with-approval](../tool-agent-with-approval).
- The tool descriptions of an MCP server go straight to the model. So connect only to servers that you trust.
- The server speaks over standard input and output, for programs on the same computer. A server for other computers needs the HTTP transport and a login.

The recipes and comments are invented.
