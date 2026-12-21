"""
Hub-and-spoke map (stage-4 curriculum), modelled on a real generated ProcDungeons map.

What the real map looks like (from a printed n_rooms=4 dungeon):
  * the player starts in an open hub (a "nexus"), not inside a room
  * corridors lead out of the hub to separate rooms
  * the diamond sits at the CENTER of one far room
  * the other rooms are dead ends (they hold monsters in the real game)

This builder makes the same shape with straight corridors:

                 [room]
                   |
        [room] -- hub -- [room]        (1 to 4 spokes; one of them holds the diamond)
                   |
                 [room]

Same ascii format as one_room_map.py: '#' wall, '%' glass, '@' player, 'O' diamond,
' ' empty; layers separated by '-'.  Everything that is not open space is solid.

Difficulty knobs:
  corridor   length of every corridor in cells (0 = the rooms touch the hub)
  n_spokes   how many rooms are attached (1 = only the diamond room, no decoys)
  room       interior size of each room (odd number so there is a center cell)
"""
import random

DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]       # east, west, south, north


def make_hub_map(corridor=2, n_spokes=1, room=9, hub=7, corr_w=3,
                 wall_height=5, seed=None):
    if room % 2 == 0 or hub % 2 == 0 or corr_w % 2 == 0:
        raise ValueError("room, hub and corr_w must be odd")
    rng = random.Random(seed)
    n_spokes = max(1, min(4, n_spokes))
    dirs = rng.sample(DIRS, n_spokes)
    target = dirs[0]                                 # this spoke holds the diamond

    hh, rh, ch = hub // 2, room // 2, corr_w // 2
    room_c = hh + 1 + corridor + 1 + rh              # distance hub-center -> room-center
    extent = room_c + rh + 1                         # half-size of the whole map
    size = 2 * extent + 1
    c = extent                                       # hub center (x and z)

    open_cells = set()
    for dx in range(-hh, hh + 1):                    # the hub
        for dz in range(-hh, hh + 1):
            open_cells.add((c + dx, c + dz))
    for (ux, uz) in dirs:
        px, pz = -uz, ux                             # perpendicular direction
        for t in range(hh + 1, room_c + rh + 1):     # along the spoke
            half = ch if t < room_c - rh else rh     # corridor width, then room width
            for p in range(-half, half + 1):
                open_cells.add((c + ux * t + px * p, c + uz * t + pz * p))

    ox, oz = c + target[0] * room_c, c + target[1] * room_c   # diamond: center of the room

    floor = ["#" * size for _ in range(size)]
    ceiling = ["%" * size for _ in range(size)]

    def wall_layer(first):
        rows = []
        for z in range(size):
            row = []
            for x in range(size):
                ch_ = "#"
                if (x, z) in open_cells:
                    ch_ = " "
                    if first and (x, z) == (c, c):
                        ch_ = "@"
                    if first and (x, z) == (ox, oz):
                        ch_ = "O"
                row.append(ch_)
            rows.append("".join(row))
        return rows

    layers = [floor, wall_layer(True)]
    layers += [wall_layer(False) for _ in range(wall_height - 1)]
    layers.append(ceiling)
    return "\n-\n".join("\n".join(layer) for layer in layers)


if __name__ == "__main__":
    for spokes in (1, 3):
        print(f"--- corridor=2, n_spokes={spokes}")
        print(make_hub_map(corridor=2, n_spokes=spokes, seed=1).split("\n-\n")[1])
