# Live smoke tests

Run 2026-12-08 02:30 against the local API.

| Case | Expected | Verdict | Flags | Top evidence | Time |
|---|---|---|---|---|---|
| Fresh real headline (BBC World RSS, today) | VERIFIED / LIKELY_TRUE | **LIKELY_TRUE** | emotional | BBC (supports); Yahoo (supports); Reuters (unrelated) | 9.4 s |
| Known debunked claim | FALSE / MISLEADING | **FALSE** | - | BBC Reality Check (These claims are false); PolitiFact (refutes); BBC (refutes) | 13.1 s |
| Satire (The Onion article URL) | SATIRE | **SATIRE** | AI 0.01 | - | 16.2 s |
| AI-written fabricated health story | AI flag + not verified | **LIKELY_FALSE** | ai_generated, opinion, AI 0.95 (flagged) | detoxwater.com (refutes); Health Dialogues (Misleading); thip.media (unrelated) | 33.4 s |

Times are wall-clock for /verify (cold cache = live web search, page fetches and NLI on an M1 CPU/MPS; 0 s = served from cache).
