"""
Flask Dashboard Server
========================
Serves the IDS dashboard and exposes REST endpoints for:
  GET  /                  → Dashboard HTML
  GET  /results           → Latest experiment results (JSON)
  POST /run               → Trigger new experiment with params
  GET  /status            → System status
  GET  /health            → Health check

Usage:
  python dashboard_server.py
  # Then open http://localhost:5000
"""

import sys
import os
import json
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from flask import Flask, jsonify, request, send_file, Response
    from flask_cors import CORS
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False
    print("[WARNING] Flask not available. Dashboard server disabled.")
    print("Install with: pip install flask flask-cors")

RESULTS_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results.json")
DASHBOARD_PATH = os.path.join(os.path.dirname(__file__), "index.html")


if FLASK_AVAILABLE:
    app = Flask(__name__)
    CORS(app)

    experiment_running = False
    experiment_progress = {"status": "idle", "message": "", "progress": 0}

    @app.route("/")
    def index():
        return send_file(DASHBOARD_PATH)

    @app.route("/results")
    def get_results():
        if os.path.exists(RESULTS_PATH):
            with open(RESULTS_PATH) as f:
                return jsonify(json.load(f))
        return jsonify({"error": "No results yet. Run experiment first."}), 404


    # ADD THIS:
    @app.route("/results.json")
    def get_results_json():
        return get_results()

    @app.route("/status")
    def status():
        return jsonify({
            "experiment_running": experiment_running,
            "results_available": os.path.exists(RESULTS_PATH),
            "progress": experiment_progress,
            "server": "Hybrid Quantum-Resilient IDS v1.0"
        })

    @app.route("/health")
    def health():
        return jsonify({"status": "ok", "timestamp": time.time()})

    @app.route("/run", methods=["POST"])
    def run_experiment_endpoint():
        global experiment_running, experiment_progress

        if experiment_running:
            return jsonify({"error": "Experiment already running"}), 409

        params = request.json or {}
        n_rounds = params.get("rounds", 6)
        n_clients = params.get("clients", 4)
        n_qubits = params.get("qubits", 4)
        n_samples = params.get("samples", 5000)

        def run_async():
            global experiment_running, experiment_progress
            experiment_running = True
            experiment_progress = {"status": "running", "message": "Loading dataset...", "progress": 10}

            try:
                from run_experiment import run_experiment
                experiment_progress["message"] = "Running FL experiments..."
                experiment_progress["progress"] = 30

                run_experiment(
                    n_rounds=n_rounds,
                    n_clients=n_clients,
                    n_qubits=n_qubits,
                    n_samples=n_samples,
                    fast_mode=False
                )

                experiment_progress = {"status": "complete", "message": "Done!", "progress": 100}
            except Exception as e:
                experiment_progress = {"status": "error", "message": str(e), "progress": 0}
            finally:
                experiment_running = False

        thread = threading.Thread(target=run_async, daemon=True)
        thread.start()

        return jsonify({
            "message": "Experiment started",
            "params": {"rounds": n_rounds, "clients": n_clients, 
                      "qubits": n_qubits, "samples": n_samples}
        })

    @app.route("/stream")
    def stream_progress():
        """Server-sent events for real-time progress."""
        def generate():
            while experiment_running:
                data = json.dumps(experiment_progress)
                yield f"data: {data}\n\n"
                time.sleep(1)
            yield f"data: {json.dumps(experiment_progress)}\n\n"

        return Response(generate(), mimetype='text/event-stream')

    def run_server(host="0.0.0.0", port=5000, debug=False):
        print(f"\n{'='*50}")
        print(f"  Quantum-Resilient IDS Dashboard")
        print(f"  URL: http://localhost:{port}")
        print(f"  API: http://localhost:{port}/results")
        print(f"{'='*50}\n")
        app.run(host=host, port=port, debug=debug, use_reloader=False)


if __name__ == "__main__":
    if not FLASK_AVAILABLE:
        print("Flask required. Install: pip install flask flask-cors")
        sys.exit(1)
    run_server()
