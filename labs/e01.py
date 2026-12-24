"""Run from repo root with a new output directory as argument."""
import csv
import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as now

import torch

dest = Path(sys.argv[1])
dest.mkdir(parents=True, exist_ok=False)
torch.manual_seed(42)
sizes = [4096, 1048576, 16777216]
meta = dict(torch=torch.__version__, cuda=torch.version.cuda, python=platform.python_version(),
            gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
            revision=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip())
start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
with (dest/'samples.csv').open('w') as f:
    writer = csv.writer(f)
    writer.writerow(['round','N','submit_us','event_us','wait_inclusive_us'])
    for r in range(3):
        for n in sizes[r:] + sizes[:r]:
            meta[f'{r}-{n}'] = subprocess.check_output([
                'nvidia-smi','--query-gpu=driver_version,temperature.gpu,power.draw,pstate,utilization.gpu',
                '--format=csv'], text=True)
            a,b = [torch.rand(n, device='cuda') for _ in range(2)]
            out = torch.empty_like(a)
            for i in range(250):
                start.record()
                t = now()
                torch.add(a,b,out=out)
                submitted = now()
                end.record()
                end.synchronize()
                done = now()
                if i >= 50:
                    writer.writerow([r,n,(submitted-t)/1000,start.elapsed_time(end)*1000,(done-t)/1000])
            torch.testing.assert_close(out.cpu(), a.cpu()+b.cpu(), rtol=0, atol=0)
(dest/'verified.json').write_text(json.dumps(meta,indent=2))
