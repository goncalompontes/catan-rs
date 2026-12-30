# catan-rs

A fast simulator for the board game Catan that searches for a good strategy from any position.

Describe the board, the pieces and your hand in a small text file. It plays the position out hundreds of
thousands of times, tries many plans, and reports which ones win most often against its bots.

About 90,000 full games per second on a 2-core 2.1 GHz Xeon (roughly 20 µs per game per core).

## Playing a real game

Keep a game file, log what happens, and ask for the next move:

    cargo build --release
    target/release/catan do games/tonight.txt "red roll 8" "build road 6:S" "end"
    target/release/catan advise games/tonight.txt

    DO THIS
      1. Offer the table 1 brick for 1 wood
    if nobody accepts
      End your turn

It compares every legal move, including trades, discards and the robber, using only what you have told it. Positions can
be read from a photo with `tools/photo.py`, which also draws the recommended place on the photo.

In 120 full three-player games against the simulated players, told only what someone at the table would see and given
a quarter of a second per decision, it won 86.7% (±6.1). The ordinary bot in the same seats won 49.2% (±8.9). Real
people are not the simulated players, so expect less at a real table.

[docs/playing.md](docs/playing.md) explains all of it, and [skill/SKILL.md](skill/SKILL.md) is a ready-made instruction
file for an AI agent that plays for you from photos.

## Analysing a position

    cargo build --release
    target/release/catan analyze boards/mesa.txt --quick          # about 10 s on 2 cores
    target/release/catan analyze boards/mesa.txt --json out.json  # full report, about 1.5 min
    target/release/catan bench boards/mesa.txt
    target/release/catan selftest
    target/release/catan rehearse --games 200 --players 3         # full games through the event log, checked against the truth
    target/release/catan people                                   # how the personalities compare
    target/release/catan tune --iters 30                          # re-tune the bots by self-play

The build targets the CPU it runs on. AVX2 is used where available, with plain Rust everywhere else.

## The report

- Best plans, found by beam search and re-tested on fresh games
- Best first target
- Timeline: average points per round, and when each step is reached
- How the wins happen
- Where to move the robber and whom to steal from
- What one more card of each kind is worth, and which 1:1 trades help
- Exact odds of affording each build, by dynamic programming
- What-ifs: other trade habits, kinds of opponent and rules

For example, from `boards/mesa.txt`:

    == PLANS, re-tested on up to 149952 fresh games each ==
     1.40% ±0.06  settle [ore 10 / sheep 8 / brick port] > city [brick 4 / wheat 3 / wood 11] > largest army > ...
     1.01% ±0.10  (free play (bot decides))
     0.16% ±0.08  (longest road first)

(Blue is far behind in that position.)

## Describing a board

`boards/mesa.txt` is a game in progress, `boards/mesa_coladas.txt` is the same game with adjacent settlements
allowed, and `boards/vazio.txt` is an empty board, for which `analyze` ranks first settlements instead.

Hexes are numbered 0-18 column by column (3, 4, 5, 4, 3), left to right, top to bottom, flat side up.
`7:SE` is the south-east corner of hex 7, and `7:N` is its north side.

| Line | Meaning |
|---|---|
| `hexes O5 W2 S6 ...` | L wood, B brick, S sheep, W wheat, O ore, D desert, each with its number |
| `port 7:N 3:1` | port on a side; `sheep`, `ore` and so on for 2:1 ports |
| `settle blue 7:SE` | also `city` and `road` |
| `hand blue wood 0 brick 1 ...` | your cards |
| `hand red ?3` | three unknown cards |
| `knights blue 1` | knights already played |
| `dev blue knight 1` | development cards in hand |
| `dev red ?2` | two unplayed development cards, unknown kind |
| `robber 10` | hex with the robber |
| `distance off` | allow adjacent settlements |

## Limits

- Win rates are against these bots, not people. Trust the ranking more than the percentages.
- The result is the best plan found, not a proof of optimal play.
- The personalities are judgement calls. They have not been fitted to records of real games.
- Offers are one card for one, or two for one. Nobody haggles, and nobody trades promises.
- You are simulated as an attentive player who makes no slips.

## The players

Bots decide only from their own cards, what everyone can see, and what they remember.

- **Card counting.** Each player keeps an estimate of every other hand from public events. After a robbery only the
  thief and the victim know which card moved. Memory fades toward a guess based on what someone's land produces.
- **Trading.** An offer goes to the whole table without knowing who can accept. Each player answers from their own
  hand and plans, and is warier of whoever is ahead.
- **Being human.** People misjudge spots, resent being robbed and differ in patience. Every game seats different
  opponents drawn from seven kinds: card counters, casual players, settlers, road builders, dev card buyers, traders
  and grudge holders. `src/mind.rs` has the numbers, and `catan people` shows how they do against each other.

`selftest` enforces the first rule: before every turn it reshuffles everything the player cannot see (other hands and
the bank, unplayed development cards, the deck, others' plans) and fails if any decision changes.

## How it is fast

- A hand is one `u64` with a byte per resource; pieces are bitboards.
- Corners are numbered along the board's zigzag lines, so neighbours are always `±1` and `±11`
  and the whole board can be searched with a few shifts.
- All build options are priced at once with AVX2.
- Derived values are cached and rebuilt only when a change can affect them. No heap allocation during a game.
- Games run in parallel with Rayon.

The state fits in L1, so instructions and unpredictable branches matter more than cache misses.

## Working on speed

    ./ab.sh "what I changed"        # paired timing, instruction count (needs valgrind), same-results check, log
    ./ab.sh "what I changed" keep   # also make it the new best, if faster and identical
    ./prof.sh                       # instructions by function and line
    ./branches.sh                   # mispredicted branches by line (run prof.sh first)
    ./pgo.sh                        # profile-guided build

`bench.log` lists the experiments so far, including the ones that failed.
`selftest` checks the rules after every turn of thousands of random games, and prints a fingerprint of all results.
`--features portable` builds the plain-Rust kernels, which must give the same fingerprint.

## License

MIT, see [LICENSE](LICENSE).

---

An unofficial fan project, not affiliated with or endorsed by Catan GmbH or Catan Studio.
