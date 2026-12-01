"""Time an unchanged baseline wrapper and record peak CUDA memory, including failed runs."""
import json
import os
import runpy
import sys
import time
from pathlib import Path

import torch

if __name__=='__main__':
    script=sys.argv.pop(1)
    sys.argv[0]=script
    sys.path.insert(0,str(Path.cwd()))
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    status='failed'
    try:
        runpy.run_path(script,run_name='__main__')
        torch.cuda.synchronize()
        status='completed'
    finally:
        report=dict(status=status,seconds=time.monotonic()-start,device=torch.cuda.get_device_name(),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
        Path(os.environ['CONFIRM_PROFILE']).write_text(json.dumps(report,indent=2),encoding='utf-8')
