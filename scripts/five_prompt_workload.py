"""Fixed synthetic five-request workload shared by traditional policy pilots."""


def prompts():
    return [
        "Amber: Reference material: " + "oak birch cedar maple pine. "*120 + "\nWrite a detailed numbered list of 100 uses for trees.",
        "Birch: Write a detailed numbered list of 100 uses for a notebook.",
        "Cypress: Reference material: " + "blue red green yellow. "*70 + "\nWrite a detailed numbered list of 100 uses for colors.",
        "Dahlia: Write a detailed numbered list of 100 uses for cardboard boxes.",
        "Elm: Reference material: " + "stone wood metal. "*50 + "\nWrite a detailed numbered list of 100 uses for building materials.",
    ]
