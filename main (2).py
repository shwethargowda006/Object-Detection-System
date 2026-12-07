"""
main.py
-------
Entry point of the project.  Run:   python main.py
"""
import tkinter as tk
from tkinter import messagebox
from src.gui import DetectionApp


def start():
    root = tk.Tk()
    try:
        DetectionApp(root)
    except FileNotFoundError as err:      # model files not downloaded yet
        messagebox.showerror("Model files missing", str(err))
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    start()
