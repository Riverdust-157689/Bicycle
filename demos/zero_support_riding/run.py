"""Portable cycling progress demo."""
import importlib.util
import sys
from pathlib import Path
bundle=Path(__file__).resolve().parent
sys.path.insert(0,str(bundle/"runtime"))
spec=importlib.util.spec_from_file_location("progress_player",bundle/"player.py")
player=importlib.util.module_from_spec(spec)
spec.loader.exec_module(player)
if __name__=="__main__":player.main(bundle)
