"""Generate matched twin prompts for the digits-vs-words pilot (stage 1 of the topic-to-circuit plan).

Each pair is two sentences that are identical except for how ONE number is written:
    digit version:  "There are 3 apples on the table."
    word version:   "There are three apples on the table."

Run from the tylerscope/ folder:
    python scripts/make_number_pairs.py
    python scripts/make_number_pairs.py --n-pairs 400 --seed 7

Writes data/number_pairs.jsonl, one pair per line, and prints sanity checks.

Design choices that keep the contrast clean (see the "From topic to circuit" recap):
    - Several templates and objects, so the direction can't just learn one sentence.
    - The number never starts the sentence, so the word version never needs a capital letter
      ("Three" vs "three" would be a second difference).
    - Every sentence ends with a full stop, so the LAST token is identical in both versions; any
      difference the model shows there must have been carried forward from the number.
    - Both versions share the same noun form (singular for 1, plural otherwise).
"""

# First we'll import argparse so the number of pairs and the seed can be set from the command line.
import argparse
# json writes one pair per line.
import json
# random does the sampling.
import random
# Path builds the output path relative to this script.
from pathlib import Path

# The fixed seed, so the same command always produces the same pairs.
RANDOM_SEED = 42
# Where the pairs are written (tylerscope/data/number_pairs.jsonl).
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "number_pairs.jsonl"

# The number bank: each digit form with its word form.
NUMBER_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
    10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen", 16: "sixteen",
    17: "seventeen", 18: "eighteen", 19: "nineteen", 20: "twenty",
}

# Objects as (singular, plural), so "1 apple" and "one apple" stay grammatical together.
OBJECTS = [
    ("apple", "apples"), ("chair", "chairs"), ("dog", "dogs"), ("book", "books"), ("car", "cars"),
    ("bird", "birds"), ("cup", "cups"), ("window", "windows"), ("student", "students"), ("tree", "trees"),
    ("coin", "coins"), ("letter", "letters"), ("boat", "boats"), ("pencil", "pencils"), ("lamp", "lamps"),
]

# Templates: {n} is the number (digit or word), {obj} the object. The number is never the first word,
# and every template ends with a full stop.
TEMPLATES = [
    "There are {n} {obj} on the table.",
    "She counted {n} {obj} in the room.",
    "We bought {n} {obj} at the market yesterday.",
    "The report lists exactly {n} {obj} in storage.",
    "After the storm, only {n} {obj} were left.",
    "He said that {n} {obj} would be enough.",
    "In the photo you can see {n} {obj} near the door.",
    "The teacher asked for {n} {obj} before lunch.",
]


def make_pair(pair_id: int, number: int, obj: tuple, template_idx: int) -> dict:
    """Build one matched pair. Returns a dict with both versions and how they were made.

    Takes in the pair's id, the number, the (singular, plural) object, and which template to use.
    """
    # Singular noun for 1, plural otherwise, the same in both versions.
    noun = obj[0] if number == 1 else obj[1]
    # The template text.
    template = TEMPLATES[template_idx]
    # A single object needs singular verbs to stay grammatical ("There is 1 boat", "only 1 boat was left").
    if number == 1:
        # Same fix in both versions, so it isn't a difference between them.
        template = template.replace("There are ", "There is ").replace(" were left", " was left")
    # The X version: the number written as digits.
    digit_text = template.format(n=str(number), obj=noun)
    # The control version: the same sentence with the number written as a word.
    word_text = template.format(n=NUMBER_WORDS[number], obj=noun)
    # Package everything, so later steps can group or filter by number, object or template.
    return {
        "pair_id": pair_id,
        "number": number,
        "object": noun,
        "template_id": template_idx,
        "digit": digit_text,
        "word": word_text,
    }


def main():
    """Generate the pairs, check them, and write them to data/number_pairs.jsonl."""
    # Read the command-line options.
    parser = argparse.ArgumentParser(description=__doc__)
    # How many pairs to make.
    parser.add_argument("--n-pairs", type=int, default=300)
    # The random seed.
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    # Parse them.
    args = parser.parse_args()

    # Seed the generator so the output is reproducible.
    rng = random.Random(args.seed)
    # Every possible (number, object, template) combination, so we can sample without repeats.
    all_combinations = []
    # Every number.
    for number in NUMBER_WORDS:
        # Every object.
        for obj in OBJECTS:
            # Every template.
            for template_idx in range(len(TEMPLATES)):
                # One combination.
                all_combinations.append((number, obj, template_idx))
    # Refuse a request for more pairs than there are distinct combinations.
    if args.n_pairs > len(all_combinations):
        # Clear message with the limit.
        raise SystemExit(f"Only {len(all_combinations)} distinct pairs are possible; asked for {args.n_pairs}.")
    # Pick that many distinct combinations at random (no duplicates).
    chosen = rng.sample(all_combinations, args.n_pairs)

    # Build the pairs.
    pairs = []
    # One pair per chosen combination.
    for pair_id, (number, obj, template_idx) in enumerate(chosen):
        # Build and keep it.
        pairs.append(make_pair(pair_id, number, obj, template_idx))

    # Sanity check 1: in every pair, the two versions differ ONLY at the number.
    for pair in pairs:
        # Split both versions into words.
        digit_words, word_words = pair["digit"].split(), pair["word"].split()
        # Same number of words.
        assert len(digit_words) == len(word_words), pair
        # Exactly one word position differs.
        differing = [idx for idx in range(len(digit_words)) if digit_words[idx] != word_words[idx]]
        # And it's the number.
        assert len(differing) == 1 and digit_words[differing[0]] == str(pair["number"]), pair
        # The number is never the first word (no capitalisation difference).
        assert differing[0] > 0, pair
        # Both end with a full stop (identical last token).
        assert pair["digit"].endswith(".") and pair["word"].endswith("."), pair
    # Sanity check 2: singular pairs use singular verbs.
    for pair in pairs:
        # Only the number-1 pairs.
        if pair["number"] == 1:
            # No plural verbs left next to a single object.
            assert "There are " not in pair["digit"] and " were left" not in pair["digit"], pair
    # Sanity check 3: no duplicate sentences.
    assert len({pair["digit"] for pair in pairs}) == len(pairs)

    # Make sure the data folder exists.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Write one JSON object per line.
    with open(OUTPUT_PATH, "w") as output_file:
        # Each pair on its own line.
        for pair in pairs:
            # Write it.
            output_file.write(json.dumps(pair) + "\n")

    # Report what was made.
    print(f"{'='*30} NUMBER PAIRS {'='*30}")
    # Count and location.
    print(f"Wrote {len(pairs)} pairs to {OUTPUT_PATH}")
    # Coverage: how many distinct numbers, objects and templates were used.
    print(f"Covers {len({p['number'] for p in pairs})} numbers, {len({p['object'] for p in pairs})} noun forms, {len({p['template_id'] for p in pairs})} templates")
    # A few examples to eyeball.
    for pair in pairs[:3]:
        # Digit version.
        print(f"  X:       {pair['digit']}")
        # Word version.
        print(f"  control: {pair['word']}")
    # Confirm the checks.
    print("Checks passed: each pair differs only at the number, never sentence-initial, same final token, singular verbs for 1, no duplicates")


# Only run main() when this file is executed directly.
if __name__ == "__main__":
    # Go.
    main()
