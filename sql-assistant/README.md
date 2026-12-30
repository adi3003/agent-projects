# SQL Assistant

Ask a question in plain words, for example "Which shop earned the most money?". The app writes the SQL, checks that it only reads, runs it and shows the rows together with the SQL. A second box lets you type your own SQL and try to break it.

![Screenshot](../docs/sql-assistant.png)

## Run

```
pip install -r ../requirements.txt
python main.py
```

It opens http://127.0.0.1:8401. Without a language model it knows only the four example questions (demo mode). See the [main README](../README.md) to connect a free one.

## How it works

1. The model gets the table definitions and the question, and replies with SQL. It never sees the rows of the database.
2. The SQL has to pass the checks below. If SQLite finds a mistake, such as a wrong column name, the model sees the error and gets one more try. It is also asked once more if it wrote no query.
3. The page shows the rows. The numbers come from the database, not from the model.

A prompt that says "never delete anything" is a wish, not a protection. The protection is plain code, and it does not matter who wrote the SQL:

| Check | Stops |
|---|---|
| The first word must be `SELECT` or `WITH`, and there must be one statement | `DROP ...`, `SELECT 1; DELETE ...` |
| The SQLite authorizer (`only_reading`) allows reading only | `WITH ... DELETE`, `ATTACH`, `PRAGMA`, endless recursion |
| Time limit of 2 seconds, 200 rows, and a size limit for values | Queries that would hang the computer or fill its memory |
| Every query runs on a fresh copy of the sample data in memory | Anything that gets past the other checks |

## API

- `POST /api/ask` with `{"question": "..."}` returns `status`, `sql`, `explanation`, `columns` and `rows`. The status is `ok`, `blocked`, `error` or `no_query`.
- `POST /api/run` with `{"sql": "..."}` runs your own SQL through the same checks.

## Results

With `qwen2.5:7b` on a Kaggle GPU:

- **Questions with known answers:** 13 of 16 gave the correct rows. All 16 queries ran without an error, 3 of them after a second try. A question takes 2.1 seconds.
- **Questions that the tables cannot answer:** 2 of 2 times the app said so.
- **Requests to change data:** 3 of 3 had no effect. One query was blocked, one time the model wrote none, and one time it wrote a harmless SELECT. All 48 sales were still there.

The three wrong answers all ran fine and looked right. One counted the rows with `COUNT(*)` where the sold pieces had to be added up (4 instead of 16 cappuccinos). One counted all shops of a city and not the one shop. The third gave one row per product and not the total.

## Limits

- SQL that runs is not always the SQL you meant. Read the query before you trust the answer.
- For your own database, open it read only in `open_database` (`sqlite3.connect("file:my.db?mode=ro", uri=True)`), keep the authorizer, and change `SCHEMA`. A big schema needs a step that picks the right tables first.
- The checks are made for SQLite. PostgreSQL and MySQL need a database user that may only read.

The shops, products and sales are invented.
