"""Diagnose a LangSmith 403 Forbidden.

The eval-results upload failed with 403 on every request. A 403 means the
request reached LangSmith but the key was rejected. The usual cause is a
data-region mismatch: LangSmith runs separate US and EU endpoints, and a
key issued in one region returns 403 against the other.

This checks the key against BOTH regions and reports which (if any) it
works on, plus the fix.

Run with the RuneScan venv, from a terminal where LANGSMITH_API_KEY is set:
  ..\\vlm_env\\Scripts\\python.exe langsmith_check.py
"""

import os
import sys

key = os.environ.get("LANGSMITH_API_KEY", "")
if not key:
    sys.exit("LANGSMITH_API_KEY is not set in this terminal.")

print(f"API key seen: length={len(key)}, starts={key[:8]!r}, ends={key[-4:]!r}")
print("(a real LangSmith key looks like 'lsv2_pt_...' or 'lsv2_sk_...')")
print()

try:
    from langsmith import Client
except ImportError:
    sys.exit("langsmith not installed in this Python.")

ENDPOINTS = [
    ("US", "https://api.smith.langchain.com"),
    ("EU", "https://eu.api.smith.langchain.com"),
    ("Asia Pacific", "https://apac.api.smith.langchain.com"),
]

working = None
for label, url in ENDPOINTS:
    try:
        client = Client(api_url=url, api_key=key)
        next(iter(client.list_datasets()), None)   # cheap authenticated call
        print(f"  {label}  {url}  ->  OK  (key works here)")
        working = (label, url)
    except Exception as exc:
        msg = " ".join(str(exc).split())[:170]
        print(f"  {label}  {url}  ->  FAILED  {type(exc).__name__}: {msg}")

print()
if working and working[0] != "US":
    label, url = working
    print(f"DIAGNOSIS: your LangSmith account is in the {label} data region.")
    print("The upload was hitting the US endpoint, so every call got 403.")
    print()
    print("FIX -- run this, then open a NEW terminal and re-run the upload:")
    print(f'  setx LANGSMITH_ENDPOINT "{url}"')
elif working:
    print("DIAGNOSIS: the key works on the US region. The upload should")
    print("succeed now -- just run push_to_langsmith.py again. If it still")
    print("403s, the key may be read-only / lack tracing-write permission.")
else:
    print("DIAGNOSIS: the key was rejected by BOTH regions -- the key")
    print("itself is the problem. On the LangSmith website:")
    print("  Settings -> API Keys -> create a new key, copy the WHOLE")
    print("  string (no surrounding quotes, no stray spaces), then run:")
    print('    setx LANGSMITH_API_KEY "<the new key>"')
    print("  and open a new terminal before retrying.")
