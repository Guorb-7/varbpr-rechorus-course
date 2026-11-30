"""Real CUDA kernel test, not just driver detection."""
import json
import sys
import torch

print('Python:', sys.executable)
print('Venv:', sys.prefix != sys.base_prefix)
print('PyTorch:', torch.__version__, 'CUDA build:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit('GPU is not accessible here. Use the system terminal outside the Codex sandbox.')
print('GPU:', torch.cuda.get_device_name(0))
print('Capability:', torch.cuda.get_device_capability(0))
print('Built architectures:', torch.cuda.get_arch_list())
x = torch.randn(256, 64, device='cuda', requires_grad=True)
y = torch.randn(64, 256, device='cuda', requires_grad=True)
(x @ y).square().mean().backward()
torch.cuda.synchronize()
assert torch.isfinite(x.grad).all()
print('PASS: CUDA matrix multiplication and backward work.')
