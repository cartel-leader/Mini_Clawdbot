import os
from dotenv import load_dotenv
from slack_sdk import WebClient
from indexer import collection, run_index_once
from tools import DISTANCE_THRESHOLD, search_knowledge_base

load_dotenv()
client = WebClient(token=os.environ["SLACK_BOT_TOKEN"])

# 1. Idempotency check (indexing twice must not increase count)
run_index_once(client)
count_1 = collection.count()
run_index_once(client)
count_2 = collection.count()
print(f"\n[Idempotency] Run 1 count: {count_1} | Run 2 count: {count_2}")
print(f"[Config] Current DISTANCE_THRESHOLD = {DISTANCE_THRESHOLD}\n")

# 2. 10 ground-truth questions + 1 out-of-scope question
queries = [
    "What is the current status of Project Alpha?",
    "When is the next team meeting?",
    "Who is responsible for handling backend development?",
    "What is the deadline for submitting the project report?",
    "How many paid leaves can an employee take in a year?",
    "Which database are we using for Project Alpha?",
    "What is the allocated budget for Project Alpha?",
    "What are the pending tasks assigned to Priya?",
    "Where should I report a technical issue?",
    "What was decided regarding the deployment strategy?",
    "What is our company policy on Mars relocation?",  # Out-of-scope: must return 0 hits
]

for idx, q in enumerate(queries, 1):
    # Raw top-1 distance check (helps tune DISTANCE_THRESHOLD if valid hits get filtered out)
    raw = collection.query(query_texts=[q], n_results=1, include=["distances", "metadatas"])
    top_dist = round(raw["distances"][0][0], 4) if raw["distances"] and raw["distances"][0] else None
    top_ch = raw["metadatas"][0][0].get("channel_name") if raw["metadatas"] and raw["metadatas"][0] else None

    print(f"Q{idx}: {q}")
    print(f"   Raw Top-1 -> channel=#{top_ch}, distance={top_dist}")
    print(f"   Tool Output -> {search_knowledge_base(client, q, k=4)}\n")