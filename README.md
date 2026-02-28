# 2. Activate it
venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
python run_experiment.py --fast


python run_experiment.py --fast --samples 1000
Want real UNSW-NB15 data? Download it from research.unsw.edu.au, save the CSV as quantum_ids/data/unsw_nb15.csv — the code auto-detects and loads it.

Flags cheatsheet
FlagDefaultWhat it does--fastoffCuts rounds to 4, epochs to 3, samples to 3000--rounds N10FL communication rounds--clients N5Number of federated IoT nodes--qubits N4Qubits in quantum circuit (more = slower but richer encoding)--samples N8000Dataset size

# Run Dashboard
python dashboard/dashboard_server.py