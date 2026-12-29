from trainlings.data import who_came_first


def evaluate(exercise, result, seed):
    x, y = who_came_first(2000, seed + 10_000)
    return (result.eval()(x).argmax(1) == y).float().mean()
