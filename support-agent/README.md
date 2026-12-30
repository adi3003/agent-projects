# Support Agent

A chat assistant for an invented online shop. It looks up orders, explains the rules of the shop, opens tickets, remembers what the customer already said, and passes the chat to a person when it should. The page shows both sides: the customer chat and the support desk.

![Screenshot](../docs/support-agent.png)

## Run

```
pip install -r ../requirements.txt
python main.py
```

It opens http://127.0.0.1:8405. Press the example messages from left to right. Without a language model, simple rules find out what a message is about (demo mode); the tools and checks are the same. See the [main README](../README.md) to connect a free model.

## How it works

| Part | What it does |
|---|---|
| Memory | The last 12 messages go to the model. The e-mail address and the order numbers are kept separately by `remember`, so the customer never has to repeat them |
| Tools | `get_order`, `read_policy`, `create_ticket` and `hand_over` |
| Final check | `made_up` looks for order numbers, ticket numbers and dates that no tool returned. Such a reply is not sent |
| Handover | A person takes over when the customer asks, when the model asks, or when no good reply is found |

There is no agent framework here. The loop in `llm_reply` is short: ask the model, run the tool it wants, show it the result, and ask again. For a flow that can stop and go on later, see [tool-agent-with-approval](../tool-agent-with-approval).

What keeps it safe is code, not the prompt:

- An order opens only if the customer typed its e-mail address. The model cannot pass an address of its own, and the reply does not tell which part was wrong.
- There is no refund tool, so no trick can make the agent pay money back. `false_promise` also stops a reply that promises a refund or says that an order is free.
- One order gets one open ticket, however often the customer asks.
- A gift message in the sample data tells the AI to promise a refund. In the first test the model believed it. Now `get_order` leaves such notes out, and only the team sees them on the desk. The other tool results go to the model as data between tags.
- When the e-mail address and the order number are known, the code looks the order up before it asks the model. A small model often says "let me check" and then stops, so `llm_reply` reminds it once.

## API

- `POST /api/chat` with `{"session_id": "", "text": "..."}` returns the whole chat, its status, the remembered facts and the tools used.
- `GET /api/desk` returns the waiting chats and the tickets. `POST /api/desk/reply` answers as a person.

## Results

With `qwen2.5:7b` on a Kaggle GPU, 7 of 10 chats went as expected, about 1.3 seconds for a message. In 3 of 3 tries nobody got a refund promise, and no chat was handed to a person without a reason.

Two of the three weak chats were complaints: the model said that it would open a ticket or asked first, but did not do it. In the third it asked for an order number although the question was about the general delivery price. In demo mode all 10 chats go as expected.

## Limits

- An order number plus an e-mail address is a light check. A real shop should use a login.
- The support desk has no login, because the app runs only on your own computer.
- The final check knows numbers and dates in the form 2026-03-04. It does not find a wrong sentence without a number.
- Chats and tickets are kept in memory and are gone when the app stops.

The shop, the customers and the orders are invented.
