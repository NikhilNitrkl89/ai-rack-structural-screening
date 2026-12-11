# Screening Legacy Data Center Floors for Heavy Liquid-Cooled AI Racks

Reproducibility package, version 1.0. Nikhil Kumar, December 2026.

## Rebuild

From the directory containing reproduce.py, use a Python environment with NumPy and Matplotlib installed. Run python -m pip install -r requirements.txt followed by python reproduce.py. The standalone distribution contains the supporting Python modules under src/dc_struct. The script refreshes the CSV files in results and writes figures and LaTeX definitions under generated. In the research workspace the script imports the same modules from the project src directory.

## Files

- gravity_screen.csv contains the 51 mass points and all published service-rating and gravity-screen calculations. The SOG and RC fields are demand divided by the modeled resistance. The two composite fields correspond to the stud arrangements described in the manuscript.
- seismic_worked_example.csv gives the two importance scenarios and the forces, moment and reactions applied to the elevated frame and calculated for the alternative raised-floor configurations. Force values are in kN. Only the one-axis moment column is unamplified. The equal-share anchor shear is a reference distribution; the reported total shear must be assigned using the actual load path.
- break_even.csv contains all 37 integer-month points on the equality curve. The cost column is incremental retrofit MEP capital in millions of US dollars per target IT megawatt and excludes the stated separate frame allowance.

Input parameters and units are given in the manuscript or next to the corresponding calculation in reproduce.py. The results represent the stated analytical examples. Product literature, standards, and sources remain with their publishers.
