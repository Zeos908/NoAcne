"""Entry point for PyInstaller (and a double-clickable launcher)."""
import multiprocessing

from noacne.main import main

if __name__ == "__main__":
    multiprocessing.freeze_support()  # scikit-learn/joblib worker processes in the frozen build
    main()
