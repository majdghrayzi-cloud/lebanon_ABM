**Publication:** https://www.oxfordjss.org/_files/ugd/a9c49e_1abc5aa49cd94eca9c7a1e49e32c4e57.pdf

## Description
This Agent-Based Model simulates how 500 households across five income brackets interact with Lebanon's three electricity sources (the state utility Électricité du Liban, private diesel generator cartels, and rooftop solar) over a six-year (2,190-day) period. Connected through a small-world neighborhood network, household agents make monthly solar adoption decisions and daily generator rationing or dropout choices based on income, savings, energy burden, and neighbor behavior, while generator cartels adjust prices dynamically in response to changes in total subscriber demand.

## Installation and Usage
Requires Python 3.7 or higher.

1. Clone the repository:
   ```bash
   git clone https://github.com/majdghrayzi-cloud/lebanon_ABM.git
   cd lebanon_ABM
   ```

2. Install the required dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```

3. Run the simulation:
   ```bash
   python lebanon_abm.py
   ```
The script prints simulation progress and summary statistics to the terminal, displays the main results figure, and runs the One-At-a-Time (OAT) sensitivity analysis to display the tornado charts after the first plot window is closed.
