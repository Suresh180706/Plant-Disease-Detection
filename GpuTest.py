import sys
import subprocess

print("Python:", sys.executable)

# Check NVIDIA driver
try:
    result = subprocess.run(
        ["nvidia-smi"],
        capture_output=True,
        text=True,
        check=True
    )
    print("\nNVIDIA driver detected!")
    print(result.stdout)
except Exception as e:
    print("\nNVIDIA driver check failed:", e)

# Check PyTorch GPU support
try:
    import torch

    print("\nPyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

        x = torch.randn(2000, 2000, device="cuda")
        y = torch.randn(2000, 2000, device="cuda")
        z = x @ y

        print("Tensor device:", z.device)
        print("GPU computation successful!")
    else:
        print("PyTorch cannot access the GPU.")
except ImportError:
    print("\nPyTorch is not installed in this environment.")