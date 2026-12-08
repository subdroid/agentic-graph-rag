import threading
import time

import requests
from pydantic import BaseModel


# All agents share this limit, so a burst of parallel searches doesn't hammer DDG at once.
MAX_CONCURRENT_REQUESTS = 2
_request_slots = threading.Semaphore(MAX_CONCURRENT_REQUESTS)

REQUEST_TIMEOUT = 8  # seconds per HTTP attempt


class DuckDuckGoSearch(BaseModel):
    query: str

def search_duck_duck_go(search_query: DuckDuckGoSearch, attempts: int = 2):
    query = search_query.query
    url = "https://api.duckduckgo.com/"
    params = {
        "q": query,
        "format": "json"
    }
    # DDG sometimes answers with an empty body (HTTP 202) or resets the connection when busy, so retry.
    for attempt in range(attempts):
        try:
            with _request_slots:  # wait for a free slot; released before any retry sleep
                return requests.get(url, params=params, timeout=REQUEST_TIMEOUT).json()
        except (requests.exceptions.JSONDecodeError, requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            time.sleep(1 + attempt)
    return {}  # still failing after retries: treat as "nothing found"


if __name__ == "__main__":
    search_query = DuckDuckGoSearch(query="What is the capital of France?")
    results = search_duck_duck_go(search_query)
    print(results)