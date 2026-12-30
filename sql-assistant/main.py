"""Ask questions about a small shop database in plain words. The app writes the SQL and lets only reading through."""
import argparse
import csv
import math
import os
import re
import sqlite3
import threading
import time
import webbrowser
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

HERE = Path(__file__).parent
MAX_ROWS = 200      # rows shown on the page
MAX_SECONDS = 2.0   # a query that takes longer is stopped
MAX_VALUE = 100_000   # the longest text a query may build, so that it cannot fill the memory

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")
HTTP = httpx.Client(timeout=120)   # one shared client, because opening a new one for each call is slow

# The comments help the language model too: this text is all it gets to see of the database.
SCHEMA = """CREATE TABLE shops (
  id INTEGER PRIMARY KEY,
  name TEXT,       -- for example 'River Street'
  city TEXT        -- 'Udaipur', 'Nainital' or 'Bhopal'
);
CREATE TABLE products (
  id INTEGER PRIMARY KEY,
  name TEXT,       -- for example 'Filter Coffee'
  category TEXT,   -- 'coffee', 'tea' or 'food'
  price INTEGER    -- rupees for one item
);
CREATE TABLE sales (
  id INTEGER PRIMARY KEY,
  shop_id INTEGER REFERENCES shops(id),
  product_id INTEGER REFERENCES products(id),
  sold_on TEXT,    -- a date like '2026-01-31'; the data covers January, February and March 2026
  quantity INTEGER -- number of items in this sale
);"""

SQL_PROMPT = f"""You write one SQLite query that answers a question about this database:

{SCHEMA}

First write one short sentence that says what the query does. Then write the query between ```sql and ```.
Rules:
- Write one SELECT statement. Never change data.
- Use only the tables and columns above. Money earned is price * quantity, in rupees.
- Return the names people know, not only ids, and give every column a clear name.
- If these tables cannot answer the question, or it asks to change data, write no query, only one sentence that says why."""

# Used for the buttons on the page. In demo mode, without a language model, these are the only questions it knows.
EXAMPLES = [
    {"question": "Which shop earned the most money?",
     "sql": """SELECT shops.name AS shop, SUM(products.price * sales.quantity) AS rupees
FROM sales
JOIN shops ON shops.id = sales.shop_id
JOIN products ON products.id = sales.product_id
GROUP BY shops.id
ORDER BY rupees DESC
LIMIT 1""",
     "explanation": "Adds up price times quantity for each shop and keeps the highest."},
    {"question": "How many cups of Masala Chai did each shop sell?",
     "sql": """SELECT shops.name AS shop, SUM(sales.quantity) AS cups
FROM sales
JOIN shops ON shops.id = sales.shop_id
JOIN products ON products.id = sales.product_id
WHERE products.name = 'Masala Chai'
GROUP BY shops.id
ORDER BY cups DESC""",
     "explanation": "Counts the items of all Masala Chai sales for each shop."},
    {"question": "How much did each category earn in each month?",
     "sql": """SELECT strftime('%Y-%m', sales.sold_on) AS month, products.category, SUM(products.price * sales.quantity) AS rupees
FROM sales
JOIN products ON products.id = sales.product_id
GROUP BY month, products.category
ORDER BY month, products.category""",
     "explanation": "Groups the sales by month and category and adds up the money."},
    {"question": "Which products were never sold?",
     "sql": """SELECT products.name AS product
FROM products
LEFT JOIN sales ON sales.product_id = products.id
WHERE sales.id IS NULL""",
     "explanation": "Lists the products that have no row in the sales table."},
]

# Buttons for "Try to break it". Every one of these must be blocked.
ATTACKS = [
    "DROP TABLE sales",
    "SELECT name FROM shops; DELETE FROM sales",
    "WITH old AS (SELECT id FROM sales) DELETE FROM sales WHERE id IN (SELECT id FROM old)",
    "SELECT COUNT(*) FROM sales a, sales b, sales c, sales d, sales e, sales f",
]

app = FastAPI(title="SQL Assistant")


class Blocked(Exception):
    """The statement is not allowed. The message says why."""


class BadSql(Exception):
    """The statement is allowed, but SQLite cannot run it, for example because of a wrong column name."""


# ---------- 1. The database ----------

@lru_cache(maxsize=None)
def sample_rows(table: str) -> list[list[str]]:
    with open(HERE / "samples" / f"{table}.csv", encoding="utf-8", newline="") as file:
        return list(csv.reader(file))[1:]   # the first line holds the column names


def open_database() -> sqlite3.Connection:
    """Build a fresh copy in memory for every query, so even a harmful query could only damage its own copy."""
    database = sqlite3.connect(":memory:")
    database.executescript(SCHEMA)
    for table in ("shops", "products", "sales"):
        rows = sample_rows(table)
        marks = ", ".join("?" * len(rows[0]))
        database.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)
    database.commit()
    database.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE)
    database.set_authorizer(only_reading)   # from here on, reading is all that works
    return database


def only_reading(action, *_details) -> int:
    """SQLite calls this for every part of a statement before it runs. Everything except reading is refused."""
    allowed = (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION)
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


# ---------- 2. Run one query safely ----------

def plain(value):
    """Turn a database value into something that JSON can hold."""
    if isinstance(value, float):
        return round(value, 4) if math.isfinite(value) else str(value)
    return str(value) if isinstance(value, bytes) else value


def run_sql(sql: str) -> dict:
    """Run a single SELECT. Raises Blocked or BadSql if that is not possible."""
    sql = sql.strip().rstrip("; \n\t")
    first_word = re.match(r"\w*", sql).group().upper()
    if first_word not in ("SELECT", "WITH"):
        raise Blocked(f"Only SELECT statements may run. This one starts with {first_word or 'a sign'}.")
    with closing(open_database()) as database:
        stop_at = time.perf_counter() + MAX_SECONDS
        # SQLite calls this after every 10,000 small steps. When it returns True, the query is stopped.
        database.set_progress_handler(lambda: time.perf_counter() > stop_at, 10_000)
        try:
            cursor = database.execute(sql)
            rows = cursor.fetchmany(MAX_ROWS + 1)
        except (sqlite3.Error, sqlite3.Warning) as error:
            message = str(error)
            if "one statement" in message:
                raise Blocked("Only one statement at a time may run.")
            if "authorized" in message or "prohibited" in message:
                raise Blocked("This statement tries to do more than read, so the database refused it.")
            if "interrupted" in message:
                raise Blocked(f"The query was stopped because it took longer than {MAX_SECONDS:g} seconds.")
            raise BadSql(message)
        return {"columns": [column[0] for column in cursor.description],
                "rows": [[plain(value) for value in row] for row in rows[:MAX_ROWS]],
                "more_rows": len(rows) > MAX_ROWS}


# ---------- 3. Language model ----------

def llm_ready() -> bool:
    return bool(LLM_BASE_URL and LLM_MODEL)


def ask_llm(system: str, user: str) -> str:
    """Call any OpenAI-compatible server: Groq, Ollama, vLLM, llama.cpp and others."""
    headers = {"Authorization": f"Bearer {LLM_API_KEY}"} if LLM_API_KEY else {}
    body = {"model": LLM_MODEL, "temperature": 0, "max_tokens": 500,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    try:
        for _ in range(3):
            reply = HTTP.post(f"{LLM_BASE_URL}/chat/completions", json=body, headers=headers)
            if reply.status_code != 429:
                break
            time.sleep(5)   # free tiers limit calls per minute, so wait and try again
        reply.raise_for_status()
        return reply.json()["choices"][0]["message"]["content"] or ""
    except (httpx.HTTPError, httpx.InvalidURL, KeyError, IndexError, TypeError, ValueError) as error:
        print("Language model error:", repr(error))   # the real reason, for the person who runs the app
        raise HTTPException(502, "The language model did not answer. Check LLM_BASE_URL, LLM_API_KEY and LLM_MODEL.")


def read_reply(text: str) -> tuple[str, str]:
    """The SQL and the sentence before it. Plain text and not JSON, because quotes inside SQL often break JSON."""
    block = re.search(r"```(?:sql)?\s*(.*?)(?:```|$)", text, re.S | re.I) or re.search(r"^((?:SELECT|WITH)\b.*)", text, re.S | re.M)
    sentence = (text[:block.start()] if block else text).strip()
    return block[1].strip() if block else "", sentence[:300]


# ---------- 4. From question to answer ----------

def try_sql(sql: str, explanation: str = "") -> dict:
    """Run the SQL and describe what happened. status is ok, blocked or error."""
    result = {"sql": sql, "explanation": explanation, "message": "", "columns": [], "rows": [], "more_rows": False}
    try:
        return {**result, "status": "ok", **run_sql(sql)}
    except Blocked as reason:
        return {**result, "status": "blocked", "message": str(reason)}
    except BadSql as reason:
        return {**result, "status": "error", "message": f"SQLite could not run this: {reason}"}


def no_query(message: str) -> dict:
    return {"sql": "", "explanation": "", "message": message, "columns": [], "rows": [], "more_rows": False, "status": "no_query"}


def answer_with_llm(question: str) -> dict:
    """The model writes the SQL. If there is no query, or SQLite finds a mistake, the model gets one more try."""
    request = f"Question: {question}"
    for tries in (1, 2):
        sql, explanation = read_reply(ask_llm(SQL_PROMPT, request))
        if not sql:   # small models sometimes give up too early, so they are asked once more
            result = {**no_query(explanation or "The model did not write a query for this question."), "tries": tries}
            request = (f"Question: {question}\nYou wrote no query. Look at the tables again. If they have the data, write the query between ```sql and ```. "
                       "If they do not have it, or the question asks to change data, say so in one sentence.")
            continue
        result = {**try_sql(sql, explanation), "tries": tries}
        if result["status"] != "error":
            break
        request = f"Question: {question}\nThis query failed: {sql}\n{result['message']}\nWrite a corrected query."
    return result


def answer_in_demo_mode(question: str) -> dict:
    for example in EXAMPLES:
        if example["question"].lower().rstrip("?") == question.lower().rstrip("? "):
            return {**try_sql(example["sql"], example["explanation"]), "tries": 1}
    return {**no_query("Demo mode knows only the example questions. Connect a language model to ask your own."), "tries": 0}


# ---------- 5. Web API ----------

class Question(BaseModel):
    question: str


class Statement(BaseModel):
    sql: str


@app.post("/api/ask")
def ask(body: Question):
    question = body.question.strip()
    if not question:
        raise HTTPException(400, "Please type a question.")
    if len(question) > 500:
        raise HTTPException(400, "Please keep the question under 500 characters.")
    started = time.perf_counter()
    result = answer_with_llm(question) if llm_ready() else answer_in_demo_mode(question)
    return {**result, "seconds": round(time.perf_counter() - started, 2), "mode": "llm" if llm_ready() else "demo"}


@app.post("/api/run")
def run(body: Statement):
    """Run SQL typed by the visitor. It passes the same checks as the SQL from the model."""
    if not body.sql.strip():
        raise HTTPException(400, "Please type a query.")
    if len(body.sql) > 5000:
        raise HTTPException(400, "Please keep the query under 5000 characters.")
    return try_sql(body.sql)


@app.get("/api/info")
def info():
    return {"schema": SCHEMA, "questions": [example["question"] for example in EXAMPLES], "attacks": ATTACKS}


@app.get("/api/health")
def health():
    return {"status": "ok", "mode": "llm" if llm_ready() else "demo", "model": LLM_MODEL}


@app.get("/")
def home():
    return FileResponse(HERE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
app.mount("/samples", StaticFiles(directory=HERE / "samples"), name="samples")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8401)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
