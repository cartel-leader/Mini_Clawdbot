from dotenv import load_dotenv
load_dotenv(".env", override=True)

import chromadb
from memory import extract_and_store_memories, retrieve_memories, forget

client = chromadb.PersistentClient(path="./chroma_db")
TEST_COL = "test_stage5_memories"
try:
    client.delete_collection(TEST_COL)
except Exception:
    pass
col = client.get_or_create_collection(name=TEST_COL, metadata={"hnsw:space": "cosine"})

SAMPLES = [
    # 6 durable messages (expected to save/update)
    ("Remember that my default GitHub repo is cartel-leader/clawdbot_mcp_test.", True),
    ("I always prefer concise bullet-point answers without fluff.", True),
    ("We decided to use cosine distance with a 0.55 threshold for memory retrieval.", True),
    ("Actually, switch my preference—give me detailed step-by-step answers from now on.", True),
    ("I am working on Mini_Clawdbot for my AI/ML internship portfolio.", True),
    ("My primary coding language is Python and I run everything on macOS.", True),
    # 4 non-durable / junk messages (expected 0 memories saved)
    ("hey bro what's up", False),
    ("brb grabbing coffee for 5 mins", False),
    ("What is the difference between L2 distance and cosine similarity?", False),
    ("ok thanks!", False),
]

junk_count = 0
print("=== Running 10-Sample Memory Extraction Test ===\n")

for idx, (msg, should_save) in enumerate(SAMPLES, 1):
    res = extract_and_store_memories(user_id="U_TEST_A", user_message=msg, collection=col)
    actions = res.get("actions", [])
    status = "PASS" if bool(actions) == should_save else "FAIL"
    if not should_save and actions:
        junk_count += len(actions)
    print(f"[{idx:02d}] ({status}) expected_save={should_save} | msg={msg!r}")
    print(f"      actions={actions}\n")

print(f"Total Junk Memories Extracted on 4 Negative Cases: {junk_count}")

# Isolation & forget checks
print("\n=== Isolation Check (User B querying User A's repo) ===")
print("User B retrieved:", repr(retrieve_memories("U_TEST_B", "What is my default GitHub repo?", collection=col)))

print("\n=== Direct Forget Verification ===")
print(forget("U_TEST_A", "default GitHub repo", collection=col))

client.delete_collection(TEST_COL)