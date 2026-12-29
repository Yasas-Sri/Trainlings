from trainlings.data import spirals


def evaluate(exercise, result, seed):
    x, y = spirals(2000, seed + 10_000)
    return (result.eval()(x).argmax(1) == (y + 1) % 3).float().mean()
