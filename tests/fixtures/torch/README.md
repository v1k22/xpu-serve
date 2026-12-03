# PyTorch checkpoints for io/torch_checkpoint.h

Written by torch 2.8.0's `torch.save` (protocol 2, the zip format), a state dict of float32, float16, bfloat16 and
int64 tensors, a parameter, a 0-d tensor and a view into another tensor's storage (offset 12):

```python
big = torch.arange(24, dtype=torch.float32).reshape(4, 6)
sd = OrderedDict(a.weight=Parameter(randn(3, 5)) (seed 0), a.bias=[1.5, -2, 3.25], half=[[0.5, -1], [2, 65504]] f16,
                 bf16=[1, -0.375, 3e38] bf16, ids=[7, -3, 2**40] i64, row_of_big=big[2], big=big, scalar=42.0)
torch.save(sd, "plain.pth"); torch.save({"generator": sd, "step": 1380000}, "nested.pth")
```
