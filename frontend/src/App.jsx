
import { useEffect, useState } from "react";
import {
  BarChart, Bar, XAxis, YAxis, Tooltip,
  ResponsiveContainer, CartesianGrid
} from "recharts";
import {
  Zap, AlertTriangle, Lightbulb, Activity
} from "lucide-react";
import "./App.css";

const API = "http://127.0.0.1:8000";

function App() {
  const [energy, setEnergy] = useState([]);
  const [anomalies, setAnomalies] = useState([]);
  const [recommendations, setRecommendations] = useState([]);
  const [priorities, setPriorities] = useState([]);
  const [simulation, setSimulation] = useState([]);
  const [error, setError] = useState("");

  useEffect(() => {
    async function loadDashboard() {
      try {
        const endpoints = [
          "/api/energy",
          "/api/anomalies",
          "/api/recommendations",
          "/api/priorities",
          "/api/simulation"
        ];

        const responses = await Promise.all(
          endpoints.map(path => fetch(`${API}${path}`))
        );

        const failed = responses.find(response => !response.ok);
        if (failed) {
          throw new Error("Some reports are unavailable. Run the Python modules first.");
        }

        const data = await Promise.all(
          responses.map(response => response.json())
        );

        setEnergy(data[0]);
        setAnomalies(data[1]);
        setRecommendations(data[2]);
        setPriorities(data[3]);
        setSimulation(data[4]);
      } catch (err) {
        setError(err.message);
      }
    }

    loadDashboard();
  }, []);

  const averageEnergy = energy.length
    ? energy.reduce((sum, row) => sum + Number(row.total_energy_kwh || 0), 0) / energy.length
    : 0;

  const chartData = energy.slice(-24).map(row => ({
    time: row.timestamp?.slice(11, 16) || "",
    energy: Number(row.total_energy_kwh || 0)
  }));

  return (
    <div className="dashboard">
      <header className="header">
        <div>
          <h1>POLARIS-X</h1>
          <p>Polar Station Intelligent Energy Management</p>
        </div>
        <span className="status">Energy Monitoring System</span>
      </header>

      {error && <p className="error">{error}</p>}

      <h2>Energy Overview</h2>

      <section className="cards">
        <div className="card">
          <Zap />
          <p>Average Energy Consumption</p>
          <h2>{averageEnergy.toFixed(2)} kWh</h2>
        </div>

        <div className="card">
          <AlertTriangle />
          <p>Detected Anomalies</p>
          <h2>{anomalies.filter(row => Number(row.anomaly_prediction) === 1).length}</h2>
        </div>

        <div className="card">
          <Lightbulb />
          <p>Recommendations</p>
          <h2>{recommendations.length}</h2>
        </div>

        <div className="card">
          <Activity />
          <p>Energy Records</p>
          <h2>{energy.length}</h2>
        </div>
      </section>

      <section className="panel">
        <h2>Recent Energy Consumption</h2>
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={chartData}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="time" />
            <YAxis />
            <Tooltip />
            <Bar dataKey="energy" name="Energy (kWh)" />
          </BarChart>
        </ResponsiveContainer>
      </section>

      <section className="panel">
        <h2>Anomaly Alerts</h2>
        {anomalies.filter(row => Number(row.anomaly_prediction) === 1).slice(0, 10).map((row, index) => (
          <p className="item" key={index}>
            <AlertTriangle size={16} />
            {row.timestamp} — Unusual energy consumption detected
          </p>
        ))}
        {anomalies.length === 0 && <p>No anomaly records available.</p>}
      </section>

      <section className="panel">
        <h2>AI Energy Recommendations</h2>
        {recommendations.slice(0, 10).map((row, index) => (
          <p className="item" key={index}>
            {row.timestamp}: {row.recommendation}
          </p>
        ))}
        {recommendations.length === 0 && <p>No recommendations available.</p>}
      </section>

      <section className="panel">
        <h2>Mission-Based Energy Priorities</h2>
        {priorities.map((row, index) => (
          <div className="item" key={index}>
            <strong>{row.equipment_category}</strong>
            — {row.mission_priority}: {row.recommended_action}
          </div>
        ))}
      </section>

      <section className="panel">
        <h2>What-If Simulation</h2>
        {simulation.map((row, index) => (
          <div className="item" key={index}>
            <strong>{row.scenario}</strong>
            — {row.estimated_energy_kwh} kWh
            — Estimated saving: {row.estimated_saving_kwh} kWh
          </div>
        ))}
      </section>

      <footer>
        POLARIS-X | AI-Based Polar Station Energy Management
      </footer>
    </div>
  );
}

export default App;
