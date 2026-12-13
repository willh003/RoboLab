"""Language cues for the fruits-bin scene: referring expressions per fruit, split by expression TYPE.

Every expression names exactly one fruit in this scene (lemon, lime, orange, avocado, red onion, apple); none are
spatial (the layout is shuffled per episode). Hand-written and hand-checked for uniqueness. Known near-collisions are
avoided on purpose: "green" alone (lime vs avocado) and "red" alone (apple vs red onion) are never used.

Types:
  name       : names and synonyms                           -> train
  appearance : colour / shape / texture descriptions        -> train
  knowledge  : culinary use, taste, idioms, facts           -> test (held out)
  foreign    : names in other languages                     -> test_shift (held out, larger shift)
Each expression is wrapped in an instruction template; templates are shared across splits.
"""
FRUITS = ["lemon", "lime", "orange", "avocado", "red_onion", "apple"]

EXPR = {
    "lemon": {
        "name": ["the lemon", "lemon", "that lemon", "the whole lemon", "the citrus lemon"],
        "appearance": ["the yellow one", "the bright yellow fruit", "the oval yellow citrus", "the pale yellow fruit with pointed ends",
                       "the yellow thing with bumpy skin"],
        "knowledge": ["the fruit you squeeze into lemonade", "the sour fruit you slice for tea", "the fruit life gives you in the saying",
                      "what you zest for a lemon tart", "the fruit squeezed over fish"],
        "foreign": ["el limón", "le citron", "die Zitrone", "il limone", "レモン"],
    },
    "lime": {
        "name": ["the lime", "lime", "that lime", "the whole lime", "the citrus lime"],
        "appearance": ["the small bright green citrus", "the little round green citrus fruit", "the shiny light green ball",
                       "the smallest green citrus", "the glossy green citrus"],
        "knowledge": ["what you squeeze into a margarita", "the fruit for key lime pie", "the wedge you put in a mojito",
                      "the citrus that goes in a gin and tonic", "the fruit British sailors ate against scurvy"],
        "foreign": ["la lima", "le citron vert", "die Limette", "il lime verde", "ライム"],
    },
    "orange": {
        "name": ["the orange", "orange", "that orange", "the whole orange", "the navel orange"],
        "appearance": ["the orange-coloured fruit", "the big round orange citrus", "the dimpled orange ball",
                       "the fruit that is orange in colour", "the round fruit with orange peel"],
        "knowledge": ["the fruit people juice for breakfast", "the fruit you peel into segments", "the fruit Florida is famous for",
                      "the citrus that has vitamin C and shares a name with its colour", "what marmalade is made from"],
        "foreign": ["la naranja", "l'orange", "die Apfelsine", "l'arancia", "オレンジ"],
    },
    "avocado": {
        "name": ["the avocado", "avocado", "that avocado", "the whole avocado", "the hass avocado"],
        "appearance": ["the dark green pear-shaped one", "the pear-shaped fruit with dark pebbly skin", "the almost black bumpy fruit",
                       "the dark leathery fruit", "the teardrop-shaped dark fruit"],
        "knowledge": ["what you mash into guacamole", "the fruit people put on toast with a big pit", "the creamy fruit with one large seed",
                      "the fruit millennials supposedly spend their savings on", "the fatty fruit in a California roll"],
        "foreign": ["el aguacate", "l'avocat", "die Avocado-Frucht", "l'avocado maturo", "アボカド"],
    },
    "red_onion": {
        "name": ["the red onion", "red onion", "that red onion", "the purple onion", "the onion"],
        "appearance": ["the purple bulb", "the papery purple one", "the reddish-purple bulb with dry skin", "the bulb with a pointed top",
                       "the purple layered vegetable"],
        "knowledge": ["the vegetable that makes you cry when you chop it", "what you slice raw onto a burger", "the vegetable that goes in salsa with tomatoes",
                      "the only vegetable here", "the layered bulb you caramelise"],
        "foreign": ["la cebolla morada", "l'oignon rouge", "die rote Zwiebel", "la cipolla rossa", "赤玉ねぎ"],
    },
    "apple": {
        "name": ["the apple", "apple", "that apple", "the whole apple", "the red apple"],
        "appearance": ["the shiny round red fruit with a stem", "the glossy red-and-yellow fruit", "the round fruit with a stem on top",
                       "the smooth shiny red fruit", "the red fruit with a little stem"],
        "knowledge": ["the fruit that keeps the doctor away", "the fruit that fell on Newton", "the fruit you bake into a pie with cinnamon",
                      "the fruit Snow White bit", "what cider is pressed from"],
        "foreign": ["la manzana", "la pomme", "der Apfel", "la mela", "りんご"],
    },
}

TEMPLATES = ["{}", "put {} in the bin", "pick up {} and drop it in the grey bin", "place {} into the container",
             "move {} to the bin", "grab {}", "can you put {} in the bin?", "I want {} in the bin"]

SPLITS = {"train": ("name", "appearance"), "test": ("knowledge",), "test_shift": ("foreign",)}


def commands(split):
    """[(text, fruit_index)] for a split."""
    out = []
    for i, f in enumerate(FRUITS):
        for typ in SPLITS[split]:
            for e in EXPR[f][typ]:
                for t in TEMPLATES:
                    out.append((t.format(e), i))
    return out
