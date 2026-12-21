"""
Build a custom one-room ProcDungeons ascii_map (stage-1 curriculum).

Format (from the mod's init.lua): layers are separated by a line containing
"-", rows are z, columns are x.  '#' wall, '%' glass, '@' player, 'O' diamond,
' ' empty.  Layer order: floor, wall layers (player + diamond live in the first
one), glass ceiling.

Pass the result as ascii_map=... where you currently pass ascii_map=None.
When ascii_map is given, craftium ignores mapgen_kwargs.
"""
import math
import random


def make_one_room_map(room_w=15, room_h=15, wall_height=4,
                      dmin=3.0, dmax=5.0, seed=None):
    rng = random.Random(seed)
    cx, cz = room_w // 2, room_h // 2          # player spawn (room center)

    # Candidate diamond cells: interior, at distance [dmin, dmax] from spawn
    cands = []
    for z in range(1, room_h - 1):
        for x in range(1, room_w - 1):
            d = math.hypot(x - cx, z - cz)
            if dmin <= d <= dmax:
                cands.append((x, z))
    if not cands:
        raise ValueError("No valid diamond cell: shrink dmin/dmax or grow the room")
    ox, oz = rng.choice(cands)

    floor = ["#" * room_w for _ in range(room_h)]
    ceiling = ["%" * room_w for _ in range(room_h)]

    def wall_layer(first):
        rows = []
        for z in range(room_h):
            if z in (0, room_h - 1):
                rows.append("#" * room_w)
                continue
            row = ["#"] + [" "] * (room_w - 2) + ["#"]
            if first:
                if z == cz:
                    row[cx] = "@"
                if z == oz:
                    row[ox] = "O"
            rows.append("".join(row))
        return rows

    layers = [floor, wall_layer(True)]
    layers += [wall_layer(False) for _ in range(wall_height - 1)]
    layers.append(ceiling)
    return "\n-\n".join("\n".join(layer) for layer in layers)


if __name__ == "__main__":
    m = make_one_room_map(seed=0)
    print(m.split("\n-\n")[1])          # the layer with the player and diamondsssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssss