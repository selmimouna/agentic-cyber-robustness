import sys, types, warnings
warnings.filterwarnings("ignore")
for m in ["tkinter","tkinter.ttk","tkinter.messagebox","tkinter.font"]:
    sys.modules.setdefault(m, types.ModuleType(m))
import nasim
