from pathlib import Path
from hashlib import sha256
from importlib.metadata import version
import platform
import sys

import torch
from sglang.srt.managers import io_struct, tokenizer_control_mixin
from sglang.srt.managers.scheduler_components import checkpoint_manager
from sglang.srt.platforms import current_platform
from sglang import _platform_stubs

root = Path(sys.argv[1]).resolve()
print('python',platform.python_version(),'system',platform.system(),platform.machine())
print('torch',torch.__version__,'pytest',version('pytest'))
print('torch_cuda_available', torch.cuda.is_available(),'torch_mps_available',torch.backends.mps.is_available())
print('upstream_platform_stubs_active', _platform_stubs._platform_stubs_installed)
print('sglang_platform',type(current_platform).__name__)
for module in (io_struct,checkpoint_manager,tokenizer_control_mixin):
    path=Path(module.__file__).resolve()
    print(sha256(path.read_bytes()).hexdigest(),path.relative_to(root))
test=root/'test/registered/unit/managers/test_scheduler_checkpoint_manager.py'
print(sha256(test.read_bytes()).hexdigest(), test.relative_to(root))
