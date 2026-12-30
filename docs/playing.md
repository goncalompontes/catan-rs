# Playing a real game with it

You (a person or an agent) look at the table and tell `catan` what happened. It keeps the record and says exactly
what to do next.

1. Read the board from a photo and write a game file.
2. Log everything that happens, one short line per event.
3. Run `advise` when it is your turn. Do what it says, log it, and ask again.

    C=target/release/catan
    $C do games/tonight.txt "red roll 8" "build road 6:S" "end"
    $C advise games/tonight.txt

## From photo to game file

Write what you see to `scan.json`: pixel positions in the photo **as displayed**, after its EXIF rotation.

    {"photo": "board.jpg",
     "hexes":  [["O5", 636, 484], ["D", 1030, 500], ...],
     "ports":  [["3:1", 1055, 72], ["sheep", 1400, 303], ...],
     "pieces": [["red", "settle", 755, 475], ["red", "road", 720, 540], ...],
     "robber": [1060, 935]}

- All 19 hexes, in any order: `L` wood, `B` brick, `S` sheep, `W` wheat, `O` ore, `D` desert, then the number.
  Point at the middle of the number token. The red numbers are 6 and 8; a black one with a dot or line is a 9.
- Pieces are `settle`, `city` or `road`. Point at the middle of the base. A road can also be given by its two ends:
  `["red", "road", x1, y1, x2, y2]`, which is safer when the photo is taken at an angle.
- Being off by up to about a fifth of a hex is fine.

Then:

    python3 tools/photo.py read scan.json > games/tonight.txt

This numbers the hexes, finds the angle of the photo, places every piece, and prints a `# CHECK` line for anything
that looks wrong. Add the lines a photo of the board cannot show (players, turn, hands; see below), then draw the
result over the photo and look at it:

    python3 tools/photo.py draw scan.json --game games/tonight.txt check.jpg

Every circle and line should sit on a piece of the same colour. Needs Python with Pillow and numpy.

**Later photos.** Write a new `scan.json` for the new photo, from any angle, and compare:

    python3 tools/photo.py read scan.json --game games/tonight.txt

It lists what is new, missing or changed, so you can log the events that explain it. The numbering stays the same.

**Showing where to play.** `--mark` highlights places on the photo, `--zoom` crops to them, `--clean` hides the rest:

    python3 tools/photo.py draw scan.json --game games/tonight.txt move.jpg --clean --zoom --mark "settle 3:NE"

Marks are `settle`, `city` or `road` with a place, or `robber` with a hex number.

## The game file

A position, then the word `log`, then one event per line. The state is rebuilt from it every time.

    players blue red yellow          # in turn order
    hero blue                        # who you play
    turn blue preroll                # or: turn blue rolled
    hexes O5 W2 S6 O10 ...           # hexes 0 to 18
    port 7:N 3:1
    port 3:N brick
    settle blue 7:SE 12:SE
    road blue 7:SW 7:S 12:S
    city red 4:W
    hand blue wood 0 brick 1 sheep 1 wheat 1 ore 0
    hand red ?3                      # three cards, kinds unknown
    dev blue knight 1                # your unplayed development cards
    dev red ?2                       # two unplayed cards, unknown kind
    knights blue 1                   # knights already played
    played roads 1 plenty 1          # other development cards already played by anyone
    longest red                      # only needed to break a tie
    robber 10
    distance on                      # off if the table allows settlements one side apart
    win 10
    log
    roll 8

For a game from the very start, leave out the pieces: `turn` then names who places first, and the opening placements
are logged like everything else.

**Places.** Hexes are numbered column by column (3, 4, 5, 4, 3), left to right and top to bottom, flat sides up.
Corners are `hex:E SE SW W NW NE`, sides are `hex:N NE SE S SW NW`. A corner or side shared by several hexes can be
named from any of them.

## Events

Events apply to the player whose turn it is. Putting a name in front (`red roll 8`) ends the previous turn if needed
and catches a skipped turn.

| Event | Example |
|---|---|
| Opening placement | `settle 14:SE road 14:SE` |
| Dice | `roll 8` or `roll 5 3` |
| Discard after a 7 | `discard blue wood 1 ore 3`, or `discard red ?` if you did not see |
| Move the robber after a 7 | `robber 11 steal red`, `robber 11 steal nobody` |
| ... when you rob or are robbed | `robber 11 steal red ore` (you know which card it was) |
| Build | `road 6:S`, `settle 3:NE`, `city 7:SE` (`build road 6:S` also works) |
| Buy a development card | `buy`; for your own: `buy knight`, or `vp`, `roads`, `plenty`, `monopoly` |
| Play a knight | `play knight 14 steal yellow` (add the card if you are involved) |
| Play Road Building | `play roads 7:S 7:SE` |
| Play Year of Plenty | `play plenty wood ore` |
| Play Monopoly | `play monopoly wood red 2 yellow 1` (how many each gave) |
| Trade between players | `trade red give sheep 1 get wood 1` (from the side of the player whose turn it is) |
| An offer nobody took | `refused give sheep 1 get wood 1` |
| Bank or port trade | `bank give wood 4 get ore 1` |
| End of turn | `end` |
| Remark | `note red said they need ore` |

Collecting cards after a roll is automatic. An illegal event is refused with a reason, and then **nothing** from that
command is saved.

## Mistakes

- Wrong event just now: `catan undo game.txt`, or `undo game.txt 3` for the last three.
- An older mistake: edit that line in the file.
- The table and the record disagree and you do not know why: `fix`.

| Fix | Example |
|---|---|
| Your exact cards | `fix hand blue wood 1 ore 2`, `fix hand blue empty` |
| Someone's card count | `fix hand red 5` |
| Development cards | `fix dev red 2`, `fix dev blue knight 1` |
| Whose turn | `fix turn red preroll`, `fix turn red rolled` |
| Robber | `fix robber 9` |
| A piece that was missed (costs nothing) | `fix road red 3:S`, `fix settle red 3:SW`, `fix city red 3:SW` |

`show` prints the record. Compare your hand and everyone's card count with the table now and then: a wrong count is the
usual sign of a missed event. Lines starting with `check:` point at events that did not add up.

## Advice

    catan advise game.txt [--secs 8] [--short]

prints the moves to make in order, the lines to log afterwards, what to do if an offer is refused, how close the other
options were, and, before a roll, what to do for each result (`--short` leaves that out). It stops at the first thing
only the table can decide: dice, a drawn card, an answer to an offer. Log that and ask again.

On someone else's turn it lists trades worth accepting. For a concrete offer:

    catan answer game.txt red gives wood 1 wants sheep 1

## What it knows

Only what you log. Hidden hands are tracked as every combination that fits, with its probability; unseen robberies are
the only thing that makes them uncertain. It does not use anything a careful player at the table could not know.
