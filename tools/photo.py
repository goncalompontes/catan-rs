#!/usr/bin/env python3
"""Turn what was seen in a photo into a board position, or compare it with a saved game.

  photo.py read scan.json                 print position lines for a new game file
  photo.py read scan.json --game g.txt    say what differs between the photo and the saved game
  photo.py draw scan.json --game g.txt out.jpg [--mark "settle 3:NE" ...] [--zoom] [--clean]
                                          draw the saved game, and where to play, over the photo

scan.json holds pixel positions in the photo as displayed (after its EXIF rotation):
  {"photo": "board.jpg",
   "hexes":  [["O5", 636, 484], ["D", 1030, 500], ... all 19, any order],
   "ports":  [["3:1", 1055, 72], ["sheep", 1400, 303], ...],
   "pieces": [["red", "settle", 755, 475], ["red", "road", 720, 540], ["blue", "city", 1, 2], ...],
   "robber": [1060, 935]}
Hexes: L wood, B brick, S sheep, W wheat, O ore, D desert, with the number; click the middle of the number token.
Pieces: the middle of the piece's base. A road may also be given by its two ends: ["red", "road", x1, y1, x2, y2]. Ports: the ratio label or the ship. Needs Pillow and numpy.
"""
import json, math, os, subprocess, sys
import numpy as np

COLS = [(3, 2), (4, 1), (5, 0), (4, 1), (3, 2)]
CORNERS = {"E": (2, 0), "SE": (1, 1), "SW": (-1, 1), "W": (-2, 0), "NW": (-1, -1), "NE": (1, -1)}
SIDES = {"N": ("NW", "NE"), "NE": ("NE", "E"), "SE": ("E", "SE"), "S": ("SE", "SW"), "SW": ("SW", "W"), "NW": ("W", "NW")}
RES = {"L": "wood", "B": "brick", "S": "sheep", "W": "wheat", "O": "ore", "D": "desert"}
COLORS = {"red": (220, 30, 45), "blue": (30, 80, 220), "yellow": (240, 160, 0), "orange": (240, 130, 0), "white": (245, 245, 245), "green": (30, 150, 60), "brown": (130, 80, 40), "black": (20, 20, 20)}

def flat(p):
    return (p[0] * 0.5, p[1] * math.sqrt(3) / 2)

HEX = [(3 * c, y0 + 2 * r) for c, (n, y0) in enumerate(COLS) for r in range(n)]
corner_of, side_of, coast = {}, {}, {}
for h, (x, y) in enumerate(HEX):
    at = {k: (x + d[0], y + d[1]) for k, d in CORNERS.items()}
    for k, p in at.items():
        corner_of.setdefault(p, f"{h}:{k}")
    for k, (a, b) in SIDES.items():
        e = tuple(sorted((at[a], at[b])))
        coast[e] = e not in side_of
        side_of.setdefault(e, f"{h}:{k}")
CORNER = {code: flat(p) for p, code in corner_of.items()}
SIDE = {code: (flat(e[0]), flat(e[1])) for e, code in side_of.items()}
COAST = [side_of[e] for e, c in coast.items() if c]
MID = {c: ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for c, (a, b) in SIDE.items()}
CENTER = [flat(p) for p in HEX]
ALIAS = {}
for h, (x, y) in enumerate(HEX):
    at = {k: (x + d[0], y + d[1]) for k, d in CORNERS.items()}
    for k, p in at.items():
        ALIAS[f"{h}:{k}"] = corner_of[p]
    for k, (a, b) in SIDES.items():
        ALIAS[f"{h}/{k}"] = side_of[tuple(sorted((at[a], at[b])))]

def stop(msg):
    sys.exit("error: " + msg)

def homography(src, dst):
    """Least-squares perspective map src -> dst, with both sides normalised first."""
    def norm(p):
        p = np.asarray(p, float); m = p.mean(0); s = np.sqrt(((p - m) ** 2).sum(1).mean() / 2)
        return np.array([[1 / s, 0, -m[0] / s], [0, 1 / s, -m[1] / s], [0, 0, 1]])
    A, B = norm(src), norm(dst)
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        x, y, _ = A @ (x, y, 1); u, v, _ = B @ (u, v, 1)
        rows += [[-x, -y, -1, 0, 0, 0, u * x, u * y, u], [0, 0, 0, -x, -y, -1, v * x, v * y, v]]
    H = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)
    H = np.linalg.inv(B) @ H @ A
    return H / H[2, 2]

def go(H, p):
    x, y, w = H @ (p[0], p[1], 1)
    return (x / w, y / w)

def fit(scan, tiles=None):
    """Number the hexes: returns (hex index for each entry, map photo -> board, map board -> photo)."""
    hx = scan["hexes"]
    if len(hx) != 19:
        stop(f"need all 19 hexes, got {len(hx)}")
    pts = np.array([h[1:3] for h in hx], float)
    mid = int(np.argmin(((pts - pts.mean(0)) ** 2).sum(1)))
    near = np.argsort(((pts - pts[mid]) ** 2).sum(1))[1:7]
    ring = sorted(near, key=lambda i: math.atan2(*(pts[i] - pts[mid])[::-1]))
    c9 = np.array(CENTER[9])
    base = sorted([h for h in range(19) if h != 9 and np.hypot(*(np.array(CENTER[h]) - c9)) < 1.8], key=lambda h: math.atan2(*(np.array(CENTER[h]) - c9)[::-1]))
    best = None
    for k in range(6):
        pairs = [(mid, 9)] + [(ring[i], base[(i + k) % 6]) for i in range(6)]
        M = np.linalg.lstsq(np.array([[*pts[i], 1] for i, _ in pairs]), np.array([CENTER[h] for _, h in pairs]), rcond=None)[0]
        guess = np.array([[*p, 1] for p in pts]) @ M
        idx = [int(np.argmin([np.hypot(*(g - np.array(c))) for c in CENTER])) for g in guess]
        if len(set(idx)) != 19:
            continue
        H = homography(pts, [CENTER[i] for i in idx])
        err = max(np.hypot(*(np.array(go(H, p)) - np.array(CENTER[i]))) for p, i in zip(pts, idx))
        turn = abs(math.degrees(math.atan2(M[0][1], M[0][0])))
        wrong = sum(tiles[i] != h[0].upper() for i, h in zip(idx, hx)) if tiles else 0
        key = (wrong, turn)
        if best is None or key < best[0]:
            best = (key, idx, H, err)
    if best is None:
        stop("the hex positions do not form a Catan board: check the coordinates")
    (wrong, turn), idx, H, err = best
    if wrong:
        bad = [f"{h[0]} (hex {i} is {tiles[i]} on record)" for i, h in zip(idx, hx) if tiles[i] != h[0].upper()]
        print("# CHECK tiles that do not match the saved game: " + ", ".join(bad))
    if err > 0.35:
        h = max(range(19), key=lambda j: np.hypot(*(np.array(go(H, pts[j])) - np.array(CENTER[idx[j]]))))
        print(f"# CHECK hex position {hx[h]} looks off by {err:.2f} hex sizes")
    return idx, H, np.linalg.inv(H)

def snap(H, xy, table, what, prefer=()):
    """Nearest place, a warning if it was a close call. A close call goes to a place in `prefer`, if one is in reach."""
    p = go(H, xy)
    d = sorted((math.dist(p, q), c) for c, q in table.items())
    if d[1][0] - d[0][0] < 0.25 and d[0][1] not in prefer:
        for x in d[1:3]:
            if x[1] in prefer and x[0] - d[0][0] < 0.25:
                d.remove(x); d.insert(0, x); break
    note = ""
    if d[0][0] > 0.45 or (abs(d[1][0] - d[0][0]) < 0.12 and d[0][1] not in prefer):
        note = f"unsure: {what} at {[round(v) for v in xy]} could be {d[0][1]} or {d[1][1]}"
    return d[0][1], note

def snap_road(H, ends, what, prefer=()):
    """A road given by both of its ends."""
    a, b = go(H, ends[:2]), go(H, ends[2:])
    def off(c):
        p, q = SIDE[c]
        return min(math.dist(a, p) + math.dist(b, q), math.dist(a, q) + math.dist(b, p)) / 2
    d = sorted((off(c) - (0.1 if c in prefer else 0), c) for c in SIDE)
    return d[0][1], "" if d[1][0] - d[0][0] > 0.12 else f"unsure: {what} could be {d[0][1]} or {d[1][1]}"

def read_scan(scan, H, record=None):
    seen, notes = {}, []
    def put(kind, code, who, what, note):
        if note:
            notes.append(note)
        if (kind, code) in seen:
            notes.append(f"two pieces on {code}: {who} {what} and {' '.join(seen[(kind, code)])}")
        seen[(kind, code)] = (who, what)
    pieces = scan.get("pieces", [])
    for who, what, *xy in pieces:
        if what not in ("settle", "city", "road"):
            stop(f"a piece is settle, city or road, not {what!r}")
        if what != "road":
            mine = {c for (k, c), v in (record or {}).items() if k == "corner" and v[0] == who}
            put("corner", *(lambda r: (r[0], who, what, r[1]))(snap(H, xy, CORNER, f"{who} {what}", mine)))
    # clear roads first, so the doubtful ones can lean on the network they must belong to
    def doubt(p):
        q = go(H, p[2:4]); d = sorted(math.dist(q, m) for m in MID.values()); return d[0] - d[1]
    for who, _, *xy in sorted((p for p in pieces if p[1] == "road"), key=doubt):
        mine = {c for (k, c), v in (record or {}).items() if k == "side" and v[0] == who}
        if not mine:
            net = {CORNER[c] for (k, c), v in seen.items() if k == "corner" and v[0] == who} | {e for (k, c), v in seen.items() if k == "side" and v[0] == who for e in SIDE[c]}
            mine = {c for c, e in SIDE.items() if (e[0] in net or e[1] in net) and ("side", c) not in seen}
        code, note = snap_road(H, xy, f"{who} road", mine) if len(xy) == 4 else snap(H, xy, MID, f"{who} road", mine)
        put("side", code, who, "road", note)
    return seen, notes

def catan(*a):
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    exe = os.environ.get("CATAN", os.path.join(here, "target/release/catan"))
    r = subprocess.run([exe, *a], capture_output=True, text=True)
    if r.returncode:
        stop(r.stderr.strip())
    return r.stdout

def check_tiles(tiles):
    out = []
    for k, n in {"L": 4, "B": 3, "S": 4, "W": 4, "O": 3, "D": 1}.items():
        c = sum(t[0] == k for t in tiles)
        if c != n:
            out.append(f"{c} {RES[k]} hexes, a standard board has {n}")
    nums = sorted(int(t[1:]) for t in tiles if t[0] != "D")
    want = sorted([2, 12] + [n for n in range(3, 12) if n != 7] * 2)
    if nums != want:
        miss, more = want[:], []
        for n in nums:
            miss.remove(n) if n in miss else more.append(n)
        out.append(f"number tokens: missing {miss}, extra {more} (6 and 9 are easy to mix up: 6 and 8 are printed in red)")
    return out

def main():
    a = sys.argv[1:]
    if len(a) < 2 or a[0] not in ("read", "draw"):
        sys.exit(__doc__)
    scan = json.load(open(a[1]))
    game = a[a.index("--game") + 1] if "--game" in a else None
    if a[0] == "read" and not game:
        idx, H, _ = fit(scan)
        tiles = [""] * 19
        for i, h in zip(idx, scan["hexes"]):
            tiles[i] = h[0].upper()
        notes = check_tiles(tiles)
        print("hexes " + " ".join(tiles))
        used = {}
        for kind, x, y in scan.get("ports", []):
            code, _ = snap(H, (x, y), {c: MID[c] for c in COAST}, "port")
            if code in used:
                notes.append(f"two ports on {code}")
            used[code] = kind
            print(f"port {code} {kind}")
        kinds = sorted(used.values())
        if kinds != sorted(["3:1"] * 4 + ["wood", "brick", "sheep", "wheat", "ore"]):
            notes.append(f"ports read: {kinds}; a standard board has four 3:1 and one of each card")
        seen, more = read_scan(scan, H)
        notes += more
        for who in dict.fromkeys(w for w, _ in seen.values()):
            for what in ("settle", "city", "road"):
                c = [k[1] for k, v in seen.items() if v == (who, what)]
                if c:
                    print(f"{what} {who} " + " ".join(c))
                if len(c) > {"settle": 5, "city": 4, "road": 15}[what]:
                    notes.append(f"{who} has {len(c)} of {what}: more than the box contains")
        near = {}
        for (kind, code), (who, what) in seen.items():
            if kind == "corner":
                for (k2, c2), v2 in seen.items():
                    if k2 == "corner" and c2 != code and math.dist(CORNER[code], CORNER[c2]) < 1.1 and (c2, code) not in near:
                        near[(code, c2)] = 1
                        notes.append(f"{who} at {code} and {v2[0]} at {c2} are only one side apart, which the official rules forbid: re-check, or use 'distance off'")
        if "robber" in scan:
            print("robber", min(range(19), key=lambda h: math.dist(go(H, scan["robber"]), CENTER[h])))
        for n in notes:
            print("# CHECK " + n)
        return
    if not game:
        stop("draw needs --game <file>")
    b = json.loads(catan("pieces", game))
    tiles = [{"desert": "D"}.get(h["name"]) or {v: k for k, v in RES.items()}[h["name"].split()[0]] + h["name"].split()[1] for h in b["hexes"]]
    idx, H, B = fit(scan, tiles)
    record = {("corner", c["code"]): (c["who"], c["what"]) for c in b["corners"] if c["who"]}
    record.update({("side", s["code"]): (s["who"], "road") for s in b["sides"] if s["who"]})
    if a[0] == "read":
        seen, notes = read_scan(scan, H, record)
        same = True
        for k, v in seen.items():
            if k not in record:
                print(f"NEW in photo: {v[0]} {v[1]} {k[1]}"); same = False
            elif record[k] != v:
                print(f"CHANGED: {k[1]} was {' '.join(record[k])}, photo shows {' '.join(v)}"); same = False
        for k, v in record.items():
            if k not in seen:
                print(f"NOT in photo: {v[0]} {v[1]} {k[1]}"); same = False
        if "robber" in scan:
            r = min(range(19), key=lambda h: math.dist(go(H, scan["robber"]), CENTER[h]))
            if r != b["robber"]:
                print(f"ROBBER moved: hex {b['robber']} -> hex {r} ({b['hexes'][r]['name']})"); same = False
        for n in notes:
            print("# CHECK " + n)
        if same:
            print("photo and saved game agree")
        return
    from PIL import Image, ImageDraw, ImageFont, ImageOps
    out = next(x for x in a[2:] if x.lower().endswith((".jpg", ".jpeg", ".png")))
    im = ImageOps.exif_transpose(Image.open(scan["photo"])).convert("RGB")
    d = ImageDraw.Draw(im)
    size = math.dist(go(B, CENTER[9]), go(B, CENTER[10])) / math.sqrt(3)
    font = lambda s: ImageFont.load_default(size=int(size * s))
    def text(p, t, s, fill=(255, 255, 255)):
        d.text(p, t, font=font(s), fill=fill, anchor="mm", stroke_width=max(2, int(size * 0.03)), stroke_fill=(0, 0, 0))
    if "--clean" not in a:
        for h in range(19):
            x, y = go(B, CENTER[h]); text((x, y - size * 0.45), f"hex {h}", 0.2)
        for (kind, code), (who, what) in record.items():
            col = COLORS.get(who, (200, 0, 200))
            if kind == "side":
                p, q = (go(B, e) for e in SIDE[code]); d.line([p, q], fill=(0, 0, 0), width=int(size * 0.13)); d.line([p, q], fill=col, width=int(size * 0.08))
            else:
                x, y = go(B, CORNER[code]); r = size * (0.24 if what == "city" else 0.17)
                d.ellipse([x - r, y - r, x + r, y + r], outline=(0, 0, 0), width=int(size * 0.09)); d.ellipse([x - r, y - r, x + r, y + r], outline=col, width=int(size * 0.06))
                if what == "city": text((x, y), "C", 0.22)
        x, y = go(B, CENTER[b["robber"]]); text((x, y + size * 0.45), "robber", 0.2)
    marks = [a[i + 1] for i, x in enumerate(a) if x == "--mark"]
    spots = []
    for n, m in enumerate(marks, 1):
        what, code = m.split()[:2]
        label = str(n) if len(marks) > 1 else ""
        glow = (0, 230, 255)
        if what in ("robber", "knight", "hex"):
            x, y = go(B, CENTER[int(code)]); r = size * 0.55
        elif what == "road":
            c = ALIAS[code.replace(":", "/")]; p, q = (go(B, e) for e in SIDE[c]); d.line([p, q], fill=(0, 0, 0), width=int(size * 0.24)); d.line([p, q], fill=glow, width=int(size * 0.16)); x, y = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2; r = 0
        else:
            x, y = go(B, CORNER[ALIAS[code]]); r = size * 0.3
        if r:
            d.ellipse([x - r, y - r, x + r, y + r], outline=(0, 0, 0), width=int(size * 0.14)); d.ellipse([x - r + 3, y - r + 3, x + r - 3, y + r - 3], outline=glow, width=int(size * 0.09))
        if label: text((x, y), label, 0.34)
        spots.append((x, y))
    if "--zoom" in a and spots:
        r = size * 2.6
        xs, ys = [p[0] for p in spots], [p[1] for p in spots]
        im = im.crop((int(max(0, min(xs) - r)), int(max(0, min(ys) - r)), int(min(im.width, max(xs) + r)), int(min(im.height, max(ys) + r))))
    if max(im.size) > 1600:
        im.thumbnail((1600, 1600))
    im.save(out, quality=88)
    print("wrote " + out)

if __name__ == "__main__":
    main()
