"""Generate the single scene used by the DSRL in-context search experiments.

icl_fruits_bin.usda = base_empty.usda + grey bin + 6 unique fruits chosen to be pairwise
confusable (lemon/lime/orange citrus, apple/red onion red-round, avocado/lime green), so that
language cues and lighting changes can make the target ambiguous while every clean test
command still names exactly one object.

The grid positions here are only the nominal layout; the training env shuffles and jitters
object positions per episode.

Usage: python icl/make_scene.py  (then settle with assets/scenes/_utils/settle_scenes.py)
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "assets/scenes/base_empty.usda"
OUT = ROOT / "assets/scenes/icl_fruits_bin.usda"

# (prim name, payload relative to assets/scenes/[, scale])
OBJECTS = [
    ("lemon", "../objects/fruits_veggies/lemon1.usd"),
    ("lime", "../objects/fruits_veggies/lime.usd"),
    ("orange", "../objects/fruits_veggies/orange1.usd"),
    ("avocado", "../objects/fruits_veggies/avocado.usd"),
    ("red_onion", "../objects/fruits_veggies/red_onion.usd"),
    ("apple", "../objects/objaverse/apple_01.usd", "(0.01, 0.01, 0.01)"),  # objaverse mesh is in cm
]
# 2 rows x 3 columns in front of the robot, left of the bin (robot base at origin, +x forward).
GRID_X = (0.42, 0.56)
GRID_Y = (0.28, 0.16, 0.04)
OBJ_Z = 0.06  # dropped slightly above the table; the settler brings them to rest
BIN_XYZ = (0.50, -0.20, 0.05)


def prim(name, payload, xyz, scale=None):
    scale_line = f"        double3 xformOp:scale = {scale}\n" if scale else "        float3 xformOp:scale = (1, 1, 1)\n"
    return (
        f'    def "{name}" (\n'
        f"        prepend payload = @{payload}@\n"
        f"    )\n"
        f"    {{\n"
        f"        quatf xformOp:orient = (1, 0, 0, 0)\n"
        f"{scale_line}"
        f"        double3 xformOp:translate = ({xyz[0]}, {xyz[1]}, {xyz[2]})\n"
        f'        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]\n'
        f"    }}\n\n"
    )


def main():
    text = BASE.read_text().replace('"./base_empty.usda"', '"./icl_fruits_bin.usda"')
    slots = [(x, y) for x in GRID_X for y in GRID_Y]
    body = prim("grey_bin", "../fixtures/grey_bin.usd", BIN_XYZ, scale="(0.007, 0.007, 0.007)")
    for obj, (x, y) in zip(OBJECTS, slots):
        name, payload, *scale = obj
        body += prim(name, payload, (x, y, OBJ_Z), scale=scale[0] if scale else None)
    # insert before the closing brace of the top-level "world" Xform (last line of the file)
    head, tail = text.rstrip().rsplit("}", 1)
    OUT.write_text(head + "\n" + body + "}" + tail + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
