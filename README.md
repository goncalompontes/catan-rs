# catan: fast Catan simulator and strategy finder

    cargo build --release
    target/release/catan analyze boards/mesa.txt --quick          # about 10 s on 2 cores (--scale 0.05: 3 s, rougher)
    target/release/catan analyze boards/mesa.txt --json out.json  # full report, about 1 min
    target/release/catan bench boards/mesa.txt
    target/release/catan selftest
    target/release/catan tune --iters 30                          # re-tune the bots by self-play

## Describing a board
See `boards/mesa.txt`. Hexes are numbered 0-18 column by column (3,4,5,4,3), left to right, top to bottom,
flat side up. `7:SE` is the south-east corner of hex 7, `7:N` its north side.
`hand red ?3` means three unknown cards. `dev blue knight 1` puts a knight in hand; `knights blue 1` means played.
`longest red` breaks a tie for longest road. With no settlements entered, `analyze` ranks opening spots instead.

## The report
Plan search (beam search with successive halving, winners re-tested on fresh games), best first target,
timeline, how wins happen, robber moves, value of each card, 1:1 trades, exact build odds, what-ifs.

## Limits
Win rates are against these bots, not people. Trades are 1:1 with a fixed acceptance rate.
Bots use hidden hands only for Monopoly and for judging whether a trade partner has a card. Plans are ordered goals, so the
result is the best plan found, not a proof of optimal play.

## Working on speed
    ./ab.sh "what I changed"        # ~5 s plus compile: paired timing, instruction count (needs valgrind), identical-results check, log
    ./ab.sh "what I changed" keep   # also make it the new best, if faster and identical
    ./prof.sh                       # instructions by function and line
    ./branches.sh                   # mispredicted branches by line (run prof.sh first)
    ./pgo.sh                        # profile-guided build
`bench.log` has every experiment so far, including the ones that failed.
`--features portable` builds the plain-Rust kernels; they must give the same fingerprint as the AVX2 ones.
The state fits in L1, so instructions and unpredictable branches matter, not cache misses.
