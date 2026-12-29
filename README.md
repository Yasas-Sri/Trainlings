# trainlings

**Your loss is going down. Your model is still broken. Find out why.**

trainlings gives you small PyTorch training scripts that run without errors and still go wrong.
You find the reason, fix the file in your own editor, and the tool retrains the model in seconds. You pass when the model really works.

> Status: early development. Nothing is released yet.

## Why
Most PyTorch exercises ask you to write code. At work, the code already exists, it runs, and the result is bad.
trainlings trains that second skill.

- **No GPU.** Every exercise trains on a normal laptop CPU in seconds.
- **No string matching.** We retrain your code and test the model on new data. Every real fix passes.
- **Wrong fixes fail.** "Train longer" and "change the learning rate" are tested too, and they do not pass.

## Three of the 18 stories
- **Exactly 0.6931, forever.** The DPO loss is 0.6931 at every step. It never moves. But the model is changing, and it gets more and more extreme.
- **Too good to be true.** 15% of the text is random. Your training loss is zero anyway.
- **Ten times faster, and wrong.** You add a KV cache. The first new token is right. After that, the text falls apart.

## Install

```bash
uvx --torch-backend cpu trainlings init
cd my-trainlings
uvx --torch-backend cpu trainlings
```

## Limits
- The models and the data are tiny and synthetic. You practise finding bugs, not training large models.
- An AI assistant can solve these for you. Then you learned nothing.

## License
MIT
