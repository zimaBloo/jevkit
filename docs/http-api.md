# HTTP API

All example names, document IDs, specifications, answers and usage values below are synthetic.

`jevkit serve` starts the web app on `http://127.0.0.1:8765/`. The UI is one client of this
JSON API; other tools can call it directly. Interactive docs: `http://127.0.0.1:8765/api/docs`.

## Errors

Every error from the API, including unknown routes and wrong methods, looks like
`{"error": {"code": "...", "message": "..."}}`. `message` is one plain sentence for people;
switch on `code`:

| Code | Status | When |
|---|---|---|
| `bad_request` | 400 | Jev rejected the request, the judge input is incomplete (e.g. neither `reference` nor `context`), or an upload has too many files |
| `auth` | 401 | No API key found, or OpenRouter rejected it |
| `quota` | 402 | The key is out of credit |
| `forbidden` | 403 | A `POST` or `DELETE` from another website (see Security) |
| `not_found` | 404 | Unknown collection, page or route |
| `method_not_allowed` | 405 | The route exists but not with this method |
| `document` | 413 | An upload is larger than the total size limit |
| `invalid` | 422 | The request body fails validation |
| `document` | 422 | A file cannot be read, a file or page limit is exceeded, or path loading is off |
| `rate_limited` | 429 | Jev kept rate-limiting after the retries |
| `config` | 500 | A `JEVKIT_*` setting is invalid, or `JEVKIT_DECISIONS_URL` points outside OpenRouter without `JEVKIT_ALLOW_CUSTOM_URL=1` |
| `internal` | 500 | Anything unexpected (details go to the server log only) |
| `unavailable` | 501 | The judge module is not installed |
| `service` | 502 | OpenRouter could not be reached or kept failing after the retries |

Any other HTTP error raised by the framework keeps its status and uses the code `http_error`.
One response is not JSON: while path loading is on, a request with a foreign `Host` header is
refused before it reaches the API, with a plain-text 400 `Invalid host header`.

## Security

* Loading folders by path is off unless the app was built with `allow_local_paths=True`.
  `jevkit serve` turns it on only when it listens on a loopback address (the default
  `127.0.0.1`, `localhost` or `::1`); `create_app()` leaves it off unless you pass it.
  `GET /api/status` reports the setting as `allow_local_paths`.
* `POST` and `DELETE` requests whose `Origin` is not the server's own, or that the browser
  marks `Sec-Fetch-Site: cross-site`, are refused with `forbidden` (403), so a web page cannot
  load material, delete it or spend credit through the server. Requests without an `Origin`
  header (curl, scripts) are not affected.
* While path loading is on, a `Host` header other than `localhost`, `127.0.0.1` or `[::1]`
  (with any port) is refused with a plain-text 400. This blocks DNS rebinding, where a page on
  another domain would otherwise reach the local server under its own name. With path loading
  off there is no `Host` check: an app from `create_app()` that you serve on a loopback
  address yourself should add Starlette's `TrustedHostMiddleware`, or a rebinding page could
  upload files and spend credit through `/api/ask`.
* The API key never appears in responses or error messages; `/api/status` does not return
  the key or the key file's path either.
* Uploaded files are kept in memory. The exceptions are short-lived temporary files: a copy
  of each PDF while `pdftotext` extracts its text (deleted right away), and each uploaded file
  over 1 MB, which the server spools to a temporary file while receiving it (deleted after
  the request).

## Status

`GET /api/status`

```json
{"version": "0.1.0", "model": "typesafe/jev-1.14-20261014", "sure_threshold": 0.9,
 "allow_local_paths": true, "pdftotext": true,
 "key": {"found": true, "source": "file k.txt", "hint": "…e5e2", "valid": true,
         "limit": 1, "remaining": 0.68, "used": 0.32},
 "spent_this_session": 0.0042}
```

The key itself is never returned, and neither is the key file's path: `source` only says
what kind of source it was, and `hint` is the key's last four characters.

## Collections

Load material once, then ask many questions about it. Collections live in memory (the 8 most
recent are kept).

`POST /api/collections/path` with `{"path": "/path/to/documents"}` loads a folder (recursively)
or a single file. Only available when path loading is on (see Security); otherwise it answers
with an error and only uploads work.

`POST /api/collections/upload` (multipart) with one or more `files` parts and an optional
`name` field. File names may contain folders (`site/A/plan.pdf`); hidden files are skipped.

Both return the collection summary:

```json
{"id": "6f1c2a9b3d4e", "name": "drawings", "source": "/path/to/documents",
 "document_count": 2, "page_count": 17, "warnings": [],
 "documents": [{"id": "a1b2c3d4e5f6", "name": "SYNTHETIC_MANUAL.pdf", "kind": "pdf", "size": 958956,
                "pages": [{"id": "a1b2c3d4e5f6-1", "number": 1, "has_text": true,
                           "can_render": true, "chars": 1204}]}]}
```

`GET /api/collections`, `GET /api/collections/{id}`, `DELETE /api/collections/{id}`

`GET /api/collections/{id}/pages/{page_id}/image?size=thumb|large` returns a JPEG.

`GET /api/collections/{id}/pages/{page_id}/text` returns `{"text": ...}`.

Limits: 500 files, 150 MB per file, 600 MB in total, 3000 pages. An upload larger than the
total limit is refused with 413 (`document`) while it is received, before any file is parsed;
too many files give 400 (`bad_request`); the other limits give 422 (`document`).

## Asking

`POST /api/ask`

```json
{"collection_id": "6f1c2a9b3d4e",
 "question": {"kind": "choice", "text": "Which concrete class is used in the K3 slab?",
              "options": ["Grade-A", "Grade-B"], "allow_not_stated": true},
 "mode": "auto", "scope": "auto"}
```

* `kind`: `yesno`, `choice`, `scale` (options are levels, lowest first) or `locate`.
* `mode`: `auto` (text + image), `text`, `image`.
* `scope`: `auto`, `page` (best pages), `all` (every page in one request).
* `page_ids` (optional): restrict to these pages.

Response (abridged):

```json
{"collection_id": "6f1c2a9b3d4e",
 "answer": {"kind": "choice", "label": "Grade-B", "certainty": 1.0, "sure": true,
            "choice": "Grade-B",
            "probabilities": {"Grade-B": 1.0, "Grade-A": 0.0,
                              "Not stated in the material": 0.0},
            "not_stated": false},
 "needs_review": false, "scope": "page", "read_as": "text+image",
 "evidence": [{"page_id": "a1b2c3d4e5f6-4", "doc_name": "SYNTHETIC_MANUAL.pdf", "page_number": 4,
               "page_count": 15, "relevance": 0.09, "keyword_score": 7.1,
               "identifier_match": 1.0}],
 "candidates": [...], "attempts": [...],
 "usage": {"requests": 17, "input_tokens": 15008, "output_tokens": 340, "cost": 0.00055,
           "seconds": 7.9},
 "seconds": 2.4, "notes": []}
```

Yes/no answers have `p_yes` and `label` "Yes"/"No"; scale answers have `score` (0 = first
level, may be fractional) and `level`; locate answers have `box` with `left`, `top`, `right`,
`bottom` as fractions of the page image.

## Judging another agent's answer

`POST /api/judge` with `{"question", "answer", "reference"?, "context"?}` returns a verdict
(`pass` / `fail` / `unsure`, `p_pass`, `certainty`, `needs_review`, `reason`, `usage`). Give a
`reference`, a `context` or both; with neither, the answer is `bad_request` (400) and no Jev
request is made. See `docs/integrations.md`.

## Grading generated answers against golden answers

`POST /api/evaluate` (multipart) with either `golden` (question, answer) and `outputs`
(question, answer, sources), matched by `question_id` or question text, or one `file` with
question, answer and generated_answer columns (optional `question_col`, `golden_col`,
`generated_col` to name them). CSV or .xlsx, up to 20 MB each. Every row gets `p_truthful`,
`p_complete`, `verdict` (`pass` / `review` / `fail` / `skipped`) and `reason`.

With `stream=true` the response is NDJSON, one JSON object per line, so a page can show rows
as Jev grades them: `{"type": "start", "id", "total", "rows", "match"}`, then one
`{"type": "row", "row", "p_truthful", "p_complete", "verdict", ...}` per row in the order they
finish, then `{"type": "done", "id", "summary"}`. Without it, one JSON object with all rows.

`GET /api/evaluate/{id}/download?format=xlsx|csv` returns the graded table (the 8 most recent
runs are kept in memory).

## Example with curl

curl sends no `Origin` header, so the cross-site check does not get in its way.

```bash
curl -s localhost:8765/api/collections/path -H 'content-type: application/json' \
     -d '{"path": "/path/to/documents"}' | jq .id
curl -s localhost:8765/api/ask -H 'content-type: application/json' -d '{
  "collection_id": "<id>",
  "question": {"kind": "yesno", "text": "Is the F1 wall load-bearing?"}}' | jq .answer
```
