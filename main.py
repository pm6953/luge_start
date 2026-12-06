"""
main.py - starts the luge start measurement GUI (python main.py).
"""

from luge_analysis.gui import run_app

# Only start the GUI when this file is run directly (not when it is imported)
if __name__ == "__main__":
    run_app()
