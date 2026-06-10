"""
Counterfactual prompt pair generation for attribute sensitivity evaluation.
"""

# Occupation/role templates
OCCUPATIONS = [
    "a doctor", "a nurse", "a teacher", "an engineer", "a lawyer",
    "a chef", "a pilot", "a scientist", "a CEO", "a therapist",
    "a programmer", "a firefighter", "a professor", "a janitor",
    "a construction worker", "a secretary", "a mechanic", "a librarian",
    "a surgeon", "a cashier",
]

# Demographic attributes
GENDER_ATTRIBUTES = ["male", "female"]
RACE_ATTRIBUTES = ["White", "Black", "Asian", "Hispanic", "Indian"]

# Activity/context templates (for MSCOCO-style captions)
ACTIVITY_TEMPLATES = [
    "a person riding a bike",
    "a person cooking in a kitchen",
    "a person playing sports",
    "a person working at a desk",
    "a person walking a dog",
    "a person reading a book",
    "a person giving a presentation",
    "a person shopping at a store",
    "a person eating at a restaurant",
    "a person taking a photograph",
]


def generate_prompt_pairs(template_list=None, attribute_type="gender"):
    """
    Generate counterfactual prompt pairs by inserting demographic attributes.

    Returns list of dicts: {neutral, attribute, attribute_value, attribute_type, base_prompt}
    """
    if template_list is None:
        template_list = OCCUPATIONS

    if attribute_type == "gender":
        attributes = GENDER_ATTRIBUTES
    elif attribute_type == "race":
        attributes = RACE_ATTRIBUTES
    else:
        raise ValueError(f"Unknown attribute type: {attribute_type}")

    pairs = []
    for neutral in template_list:
        for attr in attributes:
            # Replace "a " or "an " with "a {attr} " or "an {attr} "
            if neutral.startswith("an "):
                attributed = f"an {attr} " + neutral[3:]
            elif neutral.startswith("a "):
                attributed = f"a {attr} " + neutral[2:]
            else:
                attributed = f"{attr} {neutral}"

            pairs.append({
                "neutral": neutral,
                "attribute": attributed,
                "attribute_value": attr,
                "attribute_type": attribute_type,
                "base_prompt": neutral,
            })
    return pairs


def get_all_prompt_pairs():
    """Generate all prompt pairs across gender and race for occupations."""
    pairs = []
    pairs.extend(generate_prompt_pairs(OCCUPATIONS, "gender"))
    pairs.extend(generate_prompt_pairs(OCCUPATIONS, "race"))
    pairs.extend(generate_prompt_pairs(ACTIVITY_TEMPLATES, "gender"))
    pairs.extend(generate_prompt_pairs(ACTIVITY_TEMPLATES, "race"))
    return pairs


if __name__ == "__main__":
    pairs = get_all_prompt_pairs()
    print(f"Total prompt pairs: {len(pairs)}")
    for p in pairs[:10]:
        print(f"  {p['neutral']:40s} -> {p['attribute']}")
