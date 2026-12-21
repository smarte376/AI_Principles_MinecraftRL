"""
Two rooms joined by a straight corridor (stage-4 curriculum).

The player spawns at the center of room A.  The diamond is in room B, on the
other side of the corridor.  Same ascii format as one_room_map.py:
'#' wall, '%' glass, '@' player, 'O' diamond, ' ' empty; layers separated by '-'.

Layout (x runs left to right, z runs top to bottom):

    room A (15x15)  --corridor (1 cell wide)--  room B (15x15)

dmin / dmax here mean: how far the diamond is from the DOORWAY of room B
(the cell where the corridor enters it), measured in cells.  Small values put
the diamond right inside the door; large values put it deep in the room.
"""
import math
import random


def make_two_room_map(room_w=15, room_h=15, corridor=4, wall_height=5,
                      dmin=1.0, dmax=6.0, seed=None):
    rng = random.Random(seed)
    total_w = room_w * 2 + corridor
    cz = room_h // 2                      # corridor row (the doors are at the middle of each room)
    ax = room_w // 2                      # player spawn x (room A center)
    bx0 = room_w + corridor               # first x column of room B
    door_b = (bx0 + 1, cz)                # first interior cell of room B

    # open cells (walkable): interior of both rooms plus the corridor row
    open_cells = set()
    for x0 in (0, bx0):
        for z in range(1, room_h - 1):
            for x in range(x0 + 1, x0 + room_w - 1):
                open_cells.add((x, z))
    for x in range(room_w - 1, bx0 + 1):  # A's east wall cell .. B's west wall cell
        open_cells.add((x, cz))

    # diamond candidates: interior of room B, dmin..dmax from the doorway
    cands = []
    for z in range(1, room_h - 1):
        for x in range(bx0 + 1, bx0 + room_w - 1):
            d = math.hypot(x - door_b[0], z - door_b[1])
            if dmin <= d <= dmax:
                cands.append((x, z))
    if not cands:
        raise ValueError("No valid diamond cell: widen dmin/dmax")
    ox, oz = rng.choice(cands)

    floor = ["#" * total_w for _ in range(room_h)]
    ceiling = ["%" * total_w for _ in range(room_h)]

    def wall_layer(first):
        rows = []
        for z in range(room_h):
            row = []
            for x in range(total_w):
                if (x, z) in open_cells:
                    ch = " "
                    if first and (x, z) == (ax, cz):
                        ch = "@"
                    if first and (x, z) == (ox, oz):
                        ch = "O"
                else:
                    # walls only where a room or the corridor needs one;
                    # the gap between the rooms outside the corridor is solid too
                    ch = "#"
                row.append(ch)
            rows.append("".join(row))
        return rows

    layers = [floor, wall_layer(True)]
    layers += [wall_layer(False) for _ in range(wall_height - 1)]
    layers.append(ceiling)
    return "\n-\n".join("\n".join(layer) for layer in layers)


if __name__ == "__main__":
    m = make_two_room_map(seed=0)
    print(m.split("\n-\n")[1])          # the layer with the player and diamond
