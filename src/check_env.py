import sys
import numpy, pandas, scipy, sklearn, mne, matplotlib, seaborn

lines = [
    f"python {sys.version.split()[0]}",
    f"numpy {numpy.__version__}",
    f"pandas {pandas.__version__}",
    f"scipy {scipy.__version__}",
    f"scikit-learn {sklearn.__version__}",
    f"mne {mne.__version__}",
    f"matplotlib {matplotlib.__version__}",
    f"seaborn {seaborn.__version__}",
]
try:
    import yasa
    lines.append(f"yasa {yasa.__version__}")
except Exception as e:
    lines.append(f"yasa NOT available: {e}")

print("\n".join(lines))
with open("environment_versions.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print("Environment OK")
