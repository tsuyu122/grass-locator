"""The window opens and builds the command it runs. Skipped where there is no display."""
import unittest

try:
    import tkinter as tk

    from locator import gui
    tk.Tk().destroy()
    REASON = ""
except Exception as error:  # no tkinter, or no display on the runner
    REASON = str(error)


@unittest.skipIf(REASON, REASON)
class Window(unittest.TestCase):
    def test_opens_and_closes(self):
        root = tk.Tk()
        window = gui.Window(root)
        root.update()
        self.assertEqual(window.radius.get(), "100000")
        window.close()

    def test_command_line(self):
        args = gui.command("shot.png", "1.21.4", "stone", "500", ("70", ""))
        self.assertEqual(args[-9:], ["--version", "1.21.4", "--blocks", "stone",
                                     "--radius", "500", "--y", "70", "70"])


if __name__ == "__main__":
    unittest.main()
