"""
06b_clean_adni_light_kaggle.py -- LIGHT (unregistered, no skull-strip) ADNI clean on
a GPU runtime, for the spatial-standardisation ablation. It reuses 06_clean_adni_kaggle.py
unchanged (imported as a module, so its __main__ block does NOT run) and only turns off
MNI registration and skull-stripping. N4 bias correction and the three hippocampal-band
224x224 coronal slices are kept, which is the "baseline / simplified" pipeline the
standardisation ablation compares against the registered one.

The same SEED (42) and the same raw ADNI download are used, so the subject-level
70/15/15 split is identical to the registered run (06_clean_adni_kaggle.py) and the
comparison is like-for-like.

INPUT (attach as a Kaggle dataset): the raw ADNI-1 download tree (IDA *.xml metadata
and I<uid> DICOM folders). Keep 01_label_adni.py and 06_clean_adni_kaggle.py beside
this file (attach the code dataset).

OUTPUT (to /kaggle/working):
    adni/slices/{train,val,test}/{CN,MCI,AD}/<subject>_s<k>.png

Then zip /kaggle/working/adni/slices and upload it as a Kaggle dataset named
'ad-adni-3class-slices-light-v2'.
"""
import os, glob, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()

def _find(name):
    for p in [os.path.join(HERE, name), name] + glob.glob(f"/kaggle/input/**/{name}", recursive=True):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)

spec = importlib.util.spec_from_file_location("adni_reg", _find("06_clean_adni_kaggle.py"))
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)          # runs module top-level code, NOT main()

# ---- LIGHT pipeline overrides ----
A.DO_N4         = True               # keep bias-field correction
A.DO_REGISTER   = False              # NO MNI registration
A.DO_SKULLSTRIP = False              # NO skull-stripping

print(f"LIGHT ADNI clean -> {A.OUT}  "
      f"(register={A.DO_REGISTER}, skullstrip={A.DO_SKULLSTRIP})")
A.main()
