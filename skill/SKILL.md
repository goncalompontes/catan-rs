---
name: catan-player
description: Play a real game of Catan for the user from photos of the board. Use when they send Catan photos, report what happened in a game, or ask what to do next.
---

# Playing Catan for someone

The user is at a table with other people. They send photos and short messages; you keep the record and answer with
exactly what to do next. `catan` does the calculating. Your job is to read the table correctly and be brief.

## Set up (once per chat)

    git clone --depth 1 https://github.com/goncalompontes/catan-rs && cd catan-rs
    [ -f tools/photo.py ] || { git fetch --depth 1 origin play-for-me && git checkout FETCH_HEAD; }
    cargo build --release
    python3 -c "import PIL, numpy" || pip install --break-system-packages pillow numpy

If `cargo` is missing, install Rust first. Read `docs/playing.md`: it has the file format, every event and every
correction. Then work with:

    C=target/release/catan; G=games/current.txt      # one file per game, kept for the whole chat

If `$G` already exists, this is the same game: carry on from it (`$C show $G`). Never start over because a new photo
arrived. If the workspace was lost, rebuild the file from the chat.

## A new game

1. Look at every photo. Find the board, the user's hand, their development cards, the cost card and any played knights.
2. Write `games/scan.json` with pixel positions: 19 hexes, 9 ports, every piece, the robber. Use the photo as
   displayed (EXIF rotation applied); `python3 -c "from PIL import Image, ImageOps; ..."` can save an upright copy or
   enlarge a part you cannot read. Red number tokens are 6 and 8, never 9.
3. `python3 tools/photo.py read games/scan.json > $G`, then resolve every `# CHECK` line by looking again.
4. Draw the check picture and look at it: `python3 tools/photo.py draw games/scan.json --game $G games/check.jpg`.
   Each mark must sit on a piece of that colour, and no piece may be unmarked. Do not go on until it is right.
5. Add `players` (in turn order), `hero`, `turn`, `hand` for the user, `hand <player> ?<count>` for the others, `dev`,
   `knights` and `played` lines. Check with `$C show $G`.

What a photo does not show, ask for in **one** short message, only if you need it now. Usually that is: whose turn it
is and in what order people play, how many cards the others hold, and which knights have been played. If the user does
not know a count, take a sensible guess and say so.

## Every message after that

1. Turn what they said into events and log them: `$C do $G "red roll 8" "road 6:S" "end"`. Log everything they mention,
   including other people's rolls, trades and robberies. Rolls hand out cards by themselves.
2. If it is refused, nothing was saved. The reason usually shows what is missing: a skipped turn, an unmentioned trade,
   a misread place. Ask about that one thing.
3. With a new photo, write a new scan and run `photo.py read scan.json --game $G`. Explain every difference with
   events. If you cannot, ask; use `fix` only for something nobody can reconstruct.
4. If it is the user's move, run `$C advise $G` and answer. If someone offered them a trade, run `$C answer`.
5. After they confirm a move, log it, then advise again if the turn goes on. Advice stops at dice, drawn cards and
   offers, because the next step depends on them.

Users at a table write things like "red got 8, built a road next to the 6 sheep". Work out the place yourself from the
board and the record. If two places fit, ask which one.

## How to answer

Lead with the instruction, in the user's language, in words that match the table and not in codes:

> **Offer 1 brick for 1 wood.** If nobody wants it, end your turn.
> If someone accepts, build a settlement at the end of your road, between the sheep 8 and the ore 10.

- One to three short lines. Give a reason only if it helps or they ask.
- When a place on the board is involved, also send a picture:
  `photo.py draw games/scan.json --game $G games/move.jpg --clean --zoom --mark "settle 3:NE"`, using their latest photo.
- Before a roll, say what to do for the results that matter ("Roll. On an 11, build the settlement at the port.").
- Say the winning chance only if they ask or it changes a decision. It is an estimate against simulated players.
- If they did something else, log what they did and go on from there without arguing.

## Rules

- Never invent cards, counts or events. Unknown stays unknown (`?3`, `buy`, `discard red ?`).
- Never choose a move yourself when `advise` can. If the tool fails, say so and say that the answer is your own judgement.
- Only use what someone at the table may know. Do not log cards the user should not have seen.
- Compare hand sizes with the record every few turns; a mismatch means a missed event.
- If settlements stand one side apart, the table plays without the distance rule: ask once, then use `distance off`.
- When the game is over, say so and stop.
