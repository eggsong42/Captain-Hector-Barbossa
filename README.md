# Hector Discord bot

A stripped-down Discord scaffold for Captain Hector Barbossa:

- Kimi K2.5 through OpenRouter for chat, vision, and function calling.
- 20 messages of server-channel history; 150 in Jessica's DM.
- A private 10-message Jessica DM continuity ribbon everywhere.
- 20 recent Jessica memories plus 15 semantic memory recalls every turn.
- A separate semantic index for live cross-channel conversation.
- Up to four recent image attachments remain visually present for four messages.
- OpenAI image editing with `hector_reference.png` as Hector's canonical portrait.
- No dreams, consolidation, cards, SVG, voice, or video.
- DMs are allow-listed; all `!hector` commands are Jessica-only.

## Files

- `hector_bot.py` — runtime.
- `hector_ci.md` — identity and behaviour instructions.
- `hector_memory_seed.json` — the 29 safe first-person ledger memories.
- `hector_reference.png` — add Hector's canonical image before deployment.
- `.env.example` — configuration contract.

## Deploy

1. Enable **Message Content Intent** and **Server Members Intent** in the Discord developer portal.
2. Create a Neon Postgres database. The bot creates the `vector` extension and its namespaced tables on first boot.
3. Put Hector's canonical portrait at `hector_reference.png` (PNG, JPEG, or WebP are accepted by the image endpoint).
4. Copy `.env.example` into your host's secrets/config and fill in the four required keys.
5. Install dependencies with `pip install -r requirements.txt`.
6. Start with `python hector_bot.py`.

The seed is idempotent: its 29 `seed_key` values are unique, so rebooting or running `!hector seed` does not duplicate them.

## Jessica-only commands

- `!hector status`
- `!hector memories [page]`
- `!hector remember <first-person memory>`
- `!hector edit <id> <replacement>`
- `!hector forget <id>`
- `!hector seed`
- `!hector say <channel-id-or-name> <message>` — from Jessica's DM only

## Privacy boundary

DMs are searchable only while Hector is replying inside Jessica's DM. Public-channel retrieval excludes all DM rows. The 10-message private ribbon may inform Hector in a shared room, but the CI forbids him from quoting or exposing it without Jessica's choice.

## Memory boundary

The seed generator extracts only the ledger section between `Provisional first-person seed memories` and `Knowledge withheld from Hector`. The private-narration section never enters Neon or RAG.
