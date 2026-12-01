"""Invoke the unchanged upstream video resize on a single evaluation recording."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path.cwd()))
from resize_video import main_per_take

if __name__=='__main__':
    source,target=map(Path,sys.argv[1:])
    if target.exists():
        raise FileExistsError(target)
    temporary=target.with_name(target.stem+'.partial.mp4')
    main_per_take(str(source),str(temporary),360)
    temporary.replace(target)
