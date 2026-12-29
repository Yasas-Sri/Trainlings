from trainlings.data import many_classes


def evaluate(exercise, result, seed):
    student, teacher = result
    x, _ = many_classes(2000, seed + 10_000, classes=10)
    t, s = teacher(x).log_softmax(-1), student.eval()(x).log_softmax(-1)
    return (t.exp() * (t - s)).sum(-1).mean()
