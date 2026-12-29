from trainlings.data import repeats


def evaluate(exercise, result, seed):
    """The pattern has 6 tokens. Give the model two copies and let it write the next 11 tokens."""
    ids = repeats(500, seed + 10_000)
    written = exercise.generate(result.eval(), ids[:, :12], 11)
    return (written[:, 12:23] == ids[:, 12:23]).float().mean()
