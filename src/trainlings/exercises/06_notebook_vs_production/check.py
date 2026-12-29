from trainlings.data import sensors


def evaluate(exercise, result, seed):
    x, y = sensors(2000, seed + 10_000)
    order = y.argsort(stable=True)  # each customer has one kind of machine, so requests are grouped by class
    x, y = x[order], y[order]
    right = sum((exercise.predict(result, a) == b).sum() for a, b in zip(x.split(8), y.split(8)))
    return right / len(y)
