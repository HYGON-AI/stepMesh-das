# Modified by Hygon Information Technology Co., Ltd., 2026.
import os

# Set the HIP stream wait mode before PyTorch can initialize the runtime.
os.environ.setdefault("GPU_STREAMOPS_CP_WAIT", "1")

import torch
import fserver_lib as f
