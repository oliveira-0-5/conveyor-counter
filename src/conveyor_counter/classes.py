"""Single source of truth for class ids, shared by data prep, training, counting and the demo.

box    - rigid cardboard / paper boxes (the objects we count by default)
bag    - soft parcels: plastic mailers, sacks, handbags, backpacks, suitcases
bottle - bottles (only from synthetic copy-paste data; no real conveyor footage)

Real Roboflow data only contains `box`. `bag` and `bottle` instances come later from
COCO cut-outs pasted on belt backgrounds, and from the annotated domain frames.
"""

CLASSES: tuple[str, ...] = ("box", "bag", "bottle")
CLASS_ID: dict[str, int] = {name: i for i, name in enumerate(CLASSES)}
